package AI::Telar::Module;
# Capa de alto nivel de Module (estilo MXNet): fit, predict, save_params, load_params.
# Se carga desde Module.pm; usa PDL solo para métricas y predict.
use strict;
use warnings;
use Scalar::Util qw(blessed);
use Time::HiRes ();

# ---- bind automático con las shapes de los Input del grafo ----
sub _ensure_bound {
    my ($self, %a) = @_;
    return if $self->{_id2node};
    my @in = grep { ($_->{type} // '') eq 'Input' } @{ $self->{graph}{nodes} };
    die "bind automático: el grafo no tiene Input\n" unless @in;
    my @ds = map { [ ($_->{attrs}{name} // $_->{name} // 'data'),
                     ($_->{attrs}{shape} // $_->{out_shape} // die "Input sin shape\n") ] } @in;
    $self->bind(data_shapes => \@ds, for_training => ($a{for_training} // 1));
}

sub _data_name  { my ($self) = @_; $self->{data_shapes}[0][0] }
sub _batch_size { my ($self) = @_; $self->{data_shapes}[0][1][0] }

# fit: documentado en la POD de AI::Telar::Module

sub fit {
    my ($self, %a) = @_;
    my $it = $a{train_data} // die "fit: train_data requerido\n";
    for my $m (qw(reset next_batch get_data get_label)) {
        die "fit: train_data no implementa $m()\n" unless $it->can($m);
    }
    require AI::Telar::Data;
    require PDL;
    my $E       = $a{num_epoch} // 10;
    my $verbose = $a{verbose} // 1;
    $self->_ensure_bound(for_training => 1);
    unless ($self->{_opt}) {
        my $op = $a{optimizer_params} // {};
        $self->init_optimizer(optimizer => ($a{optimizer} // 'adam'),
                              lr    => ($op->{learning_rate} // $op->{lr} // 1e-3),
                              beta1 => $op->{beta1}, beta2 => $op->{beta2}, eps => $op->{epsilon},
                              weight_decay => $op->{weight_decay});
    }
    my $loss = lc($a{loss} // 'masked_mse');
    die "fit: loss '$loss' no soportada (masked_mse | mse | mae | huber | binary_crossentropy | sparse_categorical_crossentropy | categorical_crossentropy)\n"
        unless $loss =~ /^(masked_mse|mse|mae|huber|binary_crossentropy|sparse_categorical_crossentropy|categorical_crossentropy)$/;
    my $reg  = $loss =~ /^(mae|huber)$/;                            # como mse: la máscara solo excluye el relleno
    my $lp   = $a{loss_params} // {};
    my $beta = $lp->{grad_beta};
    my $ce   = $loss =~ /categorical_crossentropy$/;                # softmax
    my $bce  = $loss eq 'binary_crossentropy';                      # sigmoid
    my %ceo  = $ce ? (sparse => ($loss =~ /^sparse/ ? 1 : 0), from_logits => ($lp->{from_logits} ? 1 : 0)) : ();
    my @metrics = map { $_ eq 'acc' ? 'accuracy' : $_ } @{ $a{eval_metric} // [] };
    for (@metrics) {
        die "fit: eval_metric '$_' no soportada (mse | mae | accuracy)\n" unless /^(mse|mae|accuracy)$/;
        die "fit: 'accuracy' requiere una pérdida de entropía cruzada\n" if $_ eq 'accuracy' && !$ce;
        die "fit: '$_' no aplica con entropía cruzada (usa accuracy)\n" if $_ ne 'accuracy' && $ce;
    }
    my $es      = $a{early_stopping};
    my $monitor = $es ? ($es->{monitor} // 'loss') : undef;
    my $pat     = $es ? ($es->{patience} // 5) : undef;
    my $ck      = $a{checkpoint};
    my $N       = $self->_batch_size;
    my $dname   = $self->_data_name;
    my ($ones, %hist, $best, $wait);
    $wait = 0;
    my $mfh;
    if ($ck) { open $mfh, '>', "$ck-metrics.txt" or die "fit: no puedo escribir $ck-metrics.txt: $!\n"; }

    my $epoch_metrics = sub {           # (iterador, entrenar?) -> { loss, mse, mae | accuracy }
        my ($iter, $train) = @_;
        return $self->_eval_metrics($iter, $ce, \%ceo, $loss, $beta, \@metrics, $lp->{from_logits}, $lp->{delta}) unless $train;
        my (%acc, $nb, @pend);
        $iter->reset;
        while ($iter->next_batch) {
            my ($x, $mask) = @{ $iter->get_data };
            my ($y)        = @{ $iter->get_label };
            die "fit: el iterador no entrega label (get_label vacío)\n" unless $y;
            next if $x->shape->[0] != $N;                                   # tamaño distinto al bind
            my $mk = $mask;
            if ($ce) {                                                      # entropía cruzada: máscara opcional
                # la pérdida se lee al final de la época: leerla en cada paso haría esperar a la GPU
                my ($L, $acc) = $self->train_step(feeds => { $dname => $x }, label => $y, mask => $mk, loss => 'softmax_ce',
                                                  %ceo, defer => 1);
                if (ref $L) { push @pend, $L }
                else        { $acc{loss} += $L; $acc{accuracy} += $acc if grep { $_ eq 'accuracy' } @metrics }
                $nb++;
                next;
            }
            if ($loss eq 'mse' || $reg || !$mk) {
                my @s = @{ $y->shape };                                     # la máscara pondera la salida
                $ones //= AI::Telar::Tensor->from_array([ (1) x ($s[0]*$s[1]*$s[2]) ], $self->{context}, [ @s[0..2], 1 ]);
                $mk = $ones;
            } elsif ($mk->reduce_channels->to_array_flat->[0] == 0) {
                next;                                                       # máscara vacía
            }
            my $L = $reg ? $self->train_step(feeds => { $dname => $x }, label => $y, mask => $mk, loss => $loss, delta => $lp->{delta})
                  : $bce ? $self->train_step(feeds => { $dname => $x }, label => $y, mask => $mk,
                                             loss => 'sigmoid_bce', from_logits => $lp->{from_logits})
                         : $self->train_step(feeds => { $dname => $x }, label => $y, mask => $mk,
                                             ($beta ? (grad_beta => $beta) : ()));
            my $P = $self->{_last_outputs}[0];
            $acc{loss} += $L;
            if (@metrics) {
                my $d = AI::Telar::Data::tensor_to_pdl($P) - AI::Telar::Data::tensor_to_pdl($y);
                for (@metrics) { $acc{$_} += $_ eq 'mse' ? ($d*$d)->avg->sclr : $d->abs->avg->sclr }
            }
            $nb++;
        }
        die "fit: ningún batch usable (¿batch_size distinto de $N, o máscaras vacías?)\n" unless $nb;
        for (@pend) {
            my ($L, $acc) = AI::Telar::Module::_ce_read($_);
            $acc{loss} += $L;
            $acc{accuracy} += $acc if grep { $_ eq 'accuracy' } @metrics;
        }
        return { map { $_ => $acc{$_} / $nb } keys %acc };
    };

    for my $ep (0 .. $E-1) {
        $a{epoch_begin_callback}->($ep) if $a{epoch_begin_callback};    # p. ej. LearningRateScheduler
        my $t0 = Time::HiRes::time();
        my $m  = $epoch_metrics->($it, 1);
        if (my $ev = $a{eval_data}) {
            my $v = $epoch_metrics->($ev, 0);
            $m->{"val_$_"} = $v->{$_} for keys %$v;
        }
        $m->{time} = Time::HiRes::time() - $t0;
        $m->{learning_rate} = $self->{_opt}{lr} if $self->{_opt};          # lr al final de la época (como Keras)
        push @{ $hist{$_} }, $m->{$_} for keys %$m;
        my $line = join(', ', map { sprintf("%s=%.6f", $_, $m->{$_}) } grep { exists $m->{$_} }
                                  ('loss', @metrics, map({ "val_$_" } 'loss', @metrics)));
        printf "Epoch %3d: %s  (%.1f s)\n", $ep, $line, $m->{time} if $verbose;        # ASCII: se ve igual en terminal y en IPerl
        printf $mfh "Epoch %d: %s, s=%.2f\n", $ep, $line, $m->{time} if $mfh;

        my $cur = $m->{ $monitor // 'loss' };
        die "fit: early_stopping monitor '$monitor' no existe (disponibles: @{[ sort keys %$m ]})\n"
            if $monitor && !defined $cur;
        my $mode = ($es && $es->{mode} && $es->{mode} ne 'auto') ? $es->{mode} : (($monitor // 'loss') =~ /acc/ ? 'max' : 'min');
        if (!defined $best || ($mode eq 'max' ? $cur > $best : $cur < $best)) {
            ($best, $wait) = ($cur, 0);
            $hist{best_epoch} = $ep;
            $self->save_params("$ck-best.params") if $ck;
        } elsif ($es && ++$wait >= $pat) {
            print "Early stopping at epoch $ep (best: epoch $hist{best_epoch}, $monitor=$best)\n" if $verbose;
            $a{epoch_end_callback}->($ep, $m) if $a{epoch_end_callback};
            last;
        }
        $a{epoch_end_callback}->($ep, $m) if $a{epoch_end_callback};
    }
    close $mfh if $mfh;
    return \%hist;
}

# Métricas de validación sobre todas las muestras del iterador. Un batch más chico que el del bind (el
# último, con last_batch => 'keep') se rellena con ceros y el relleno lleva peso 0 en la máscara; cada batch
# pesa según su denominador (suma de la máscara), así el resultado es la media sobre las muestras.
sub _eval_metrics {
    my ($self, $iter, $ce, $ceo, $loss, $beta, $metrics, $from_logits, $delta) = @_;
    my $N     = $self->_batch_size;
    my $dname = $self->_data_name;
    my $ctx   = $self->{context};
    my $T     = 'AI::Telar::Tensor';
    my $pad   = sub {                                                       # tensor [k,...] -> [N,...]
        my ($t, $k) = @_;
        return undef unless $t;
        my $p = AI::Telar::Data::tensor_to_pdl($t);
        return AI::Telar::Data::pdl_to_tensor($p->glue(0, PDL->zeroes(PDL::float(), $N - $k, ($p->dims)[1 .. 3]))->sever, $ctx);
    };
    my (%sum, $D, %ms, $mc);
    $iter->reset;
    while ($iter->next_batch) {
        my ($x, $mask) = @{ $iter->get_data };
        my ($y)        = @{ $iter->get_label };
        die "fit: el iterador no entrega label (get_label vacío)\n" unless $y;
        my $k = $x->shape->[0];
        next if $k > $N;
        my $mk = $mask;
        if ($k < $N) {
            ($x, $y, $mk) = map { $pad->($_, $k) } $x, $y, $mk;
            my @s   = @{ $y->shape };
            my $per = $s[1] * $s[2];
            my $valid = $T->from_array([ (1) x ($k * $per), (0) x (($N - $k) * $per) ], $ctx, [ @s[0 .. 2], 1 ]);
            $mk = $mk ? $T->from_array([ map { $_->[0] * $_->[1] } _zip($mk->to_array_flat, $valid->to_array_flat) ], $ctx, [ @s[0 .. 2], 1 ])
                      : $valid;
        }
        if ($ce) {
            $self->forward({ $dname => $x }, is_train => 1, training => 0);    # la cinta trae los logits
            my $Z = $self->{_last_outputs}[0];
            my ($L, undef, $acc) = $self->softmax_ce_loss($Z, $y, $mk, %$ceo);
            delete $self->{_tape};
            my $den;
            if ($mk) { $den = $mk->reduce_channels->to_array_flat->[0] }
            else     { my @z = @{ $Z->shape }; $den = 1; $den *= $z[$_] for 0 .. $#z - 1 }
            next unless $den > 0;
            $sum{loss} += $L * $den;
            $sum{accuracy} += $acc * $den if grep { $_ eq 'accuracy' } @$metrics;
            $D += $den;
            next;
        }
        my @s = @{ $y->shape };
        if ($loss =~ /^(mse|mae|huber)$/ || !$mk) {
            if ($k == $N) { $mk = $T->from_array([ (1) x ($N * $s[1] * $s[2]) ], $ctx, [ @s[0 .. 2], 1 ]) }
            elsif ($loss =~ /^(mse|mae|huber)$/) {                          # ignoran la máscara del usuario
                my $per = $s[1] * $s[2];
                $mk = $T->from_array([ (1) x ($k * $per), (0) x (($N - $k) * $per) ], $ctx, [ @s[0 .. 2], 1 ]);
            }
        }
        my $sm = $mk->reduce_channels->to_array_flat->[0];
        next unless $sm > 0;                                                # máscara vacía
        my ($P, $L);
        if ($loss eq 'binary_crossentropy') {
            $P = $self->forward({ $dname => $x }, is_train => 1, training => 0);    # la cinta trae los logits
            ($L) = $self->sigmoid_bce_loss($P, $y, $mk, from_logits => $from_logits);
            delete $self->{_tape};
        } elsif ($loss eq 'mae' || $loss eq 'huber') {
            $P = $self->forward({ $dname => $x });
            ($L) = $self->reg_loss($P, $y, $mk, type => $loss, delta => $delta);
        } else {
            $P = $self->forward({ $dname => $x });
            ($L) = $self->mse_mask_loss($P, $y, $mk, ($beta ? (grad_beta => $beta) : ()));
        }
        my $den = $s[3] * $sm;                                              # el denominador de la pérdida (C·Σm)
        $sum{loss} += $L * $den;
        $D += $den;
        if (@$metrics) {
            my $d = (AI::Telar::Data::tensor_to_pdl($P) - AI::Telar::Data::tensor_to_pdl($y))->slice('0:' . ($k - 1));
            $ms{mse} += ($d * $d)->sum->sclr;
            $ms{mae} += $d->abs->sum->sclr;
            $mc += $d->nelem;
        }
    }
    die "fit: ningún batch de validación usable\n" unless $D;
    my %r = (loss => $sum{loss} / $D);
    $r{accuracy} = $sum{accuracy} / $D if exists $sum{accuracy};
    for (@$metrics) { next if $_ eq 'accuracy'; $r{$_} = $ms{$_} / $mc if $mc }
    return \%r;
}
sub _zip { my ($p, $q) = @_; map { [ $p->[$_], $q->[$_] ] } 0 .. $#$p }

# predict: documentado en la POD de AI::Telar::Module

sub predict {
    my ($self, $in, %a) = @_;
    require AI::Telar::Data;
    require PDL;
    $self->_ensure_bound(for_training => 0);
    my $N = $self->_batch_size;
    my $dname = $self->_data_name;
    my @outs;
    if (blessed($in) && $in->isa('PDL')) {
        die "predict: se espera PDL (N,C,H,W)\n" unless $in->ndims == 4;
        require AI::Telar::Tensor;
        my ($n, $C, $H, $W) = $in->dims;
        # Una sola transposición para toda la entrada: (N,C,H,W) -> (C,W,H,N) = NHWC [N,H,W,C] contiguo.
        # Así cada batch es un tramo contiguo de memoria (antes: un corte con saltos en N y otra
        # transposición por batch en pdl_to_tensor).
        my $all = $in->reorder(1, 3, 2, 0)->float->sever;
        my @pend;
        for (my $i = 0; $i < $n; $i += $N) {
            my $j = $i + $N - 1; $j = $n - 1 if $j > $n - 1;
            my $k = $j - $i + 1;
            my $chunk = $all->slice(":,:,:,$i:$j");
            $chunk = $chunk->glue(3, PDL->zeroes(PDL::float(), $C, $W, $H, $N - $k)) if $k < $N;
            my $t = AI::Telar::Tensor->from_pdl_packed($chunk->sever, $self->{context}, [ $N, $H, $W, $C ]);
            push @pend, [ scalar $self->forward({ $dname => $t }), $k ];
        }
        # Las salidas se leen al final: mientras la GPU calcula un batch, la CPU ya encola el siguiente
        # (antes se esperaba a la GPU en cada batch). Cada forward crea tensores de salida nuevos.
        for (@pend) {
            my ($o, $k) = @$_;
            my $y = AI::Telar::Data::tensor_to_pdl($o);
            push @outs, $k < $N ? $y->slice("0:" . ($k-1) . ",:,:,:")->sever : $y;
        }
    } elsif (blessed($in) && $in->can('next_batch')) {
        $in->reset;
        while ($in->next_batch) {
            my ($x) = @{ $in->get_data };
            next if $x->shape->[0] != $N;
            push @outs, AI::Telar::Data::tensor_to_pdl($self->forward({ $dname => $x }));
        }
    } else {
        die "predict: se espera un PDL (N,C,H,W) o un iterador\n";
    }
    die "predict: no hubo batches\n" unless @outs;
    my $first = shift @outs;
    return @outs ? $first->glue(0, @outs) : $first;
}

# save_params / load_params: documentado en la POD de AI::Telar::Module

sub save_params {
    my ($self, $file) = @_;
    $self->_bn_commit if $self->can('_bn_commit');
    open my $fh, '>:raw', $file or die "save_params: no puedo escribir $file: $!\n";
    print $fh "Telar-params 1\n";
    for my $name (sort keys %{ $self->{params} }) {
        my $t = $self->{params}{$name};
        my @s = @{ $t->shape };
        print $fh join(' ', $name, @s), "\n";
        print $fh $t->to_packed;
    }
    close $fh or die "save_params: error al cerrar $file: $!\n";
    return $self;
}

sub load_params {
    my ($self, $file) = @_;
    $self->_ensure_bound(for_training => 0);
    open my $fh, '<:raw', $file or die "load_params: no puedo leer $file: $!\n";
    my $hdr = <$fh>;
    die "load_params: $file no es un archivo de parámetros de Telar\n" unless defined $hdr && $hdr =~ /^(?:Telar|XFlow|MetalFlow)-params 1$/;   # XFlow, MetalFlow: nombres anteriores
    my %seen;
    while (defined(my $line = <$fh>)) {
        chomp $line;
        my ($name, @s) = split ' ', $line;
        my $n = 1; $n *= $_ for @s;
        my $got = read($fh, my $buf, 4*$n);
        die "load_params: $file truncado en '$name'\n" unless defined $got && $got == 4*$n;
        my $cur = $self->{params}{$name} or die "load_params: el modelo no tiene el parámetro '$name'\n";
        my @cs = @{ $cur->shape };
        die "load_params: '$name' tiene shape [@s] en el archivo y [@cs] en el modelo\n" unless "@s" eq "@cs";
        $self->set_param($name, [ unpack('f*', $buf) ]);
        $seen{$name} = 1;
    }
    my @faltan = grep { !$seen{$_} } sort keys %{ $self->{params} };
    die "load_params: faltan en $file: @faltan\n" if @faltan;
    return $self;
}

1;
