#!/usr/bin/env perl
# t/31-grad-graph.t
# Grad-check del grafo (fase A, docs/DISENO-backward-grafo.md §8):
# forward en GPU (Module, con fusiones) + backward de referencia en host.
# Derivada direccional: para cada parámetro y la entrada, con v aleatorio,
#     grad·v  ~  (L(θ+hv) - L(θ-hv)) / 2h,     L = Σ R ⊙ Y   (R fijo => dY = R)
# Al final: SGD baja la pérdida MSE con máscara.
use strict; use warnings;
use Test::More;
use List::Util qw(sum max);
use Scalar::Util ();
use AI::Telar;
use AI::Telar::Graph;
use AI::Telar::DSL;
use AI::Telar::Module;
use AI::Telar::Backward;

my $ctx = AI::Telar->context;

sub T   { my ($a,$s) = @_; AI::Telar::Tensor->from_array([@$a], $ctx, [@$s]) }
sub rnd { [ map { 2*rand()-1 } 1..$_[0] ] }
sub dot { my ($a,$b) = @_; sum(map { $a->[$_]*$b->[$_] } 0..$#$a) }
sub numel { my $n = 1; $n *= $_ for @{$_[0]}; $n }

# --- casos: cada uno arma el grafo sobre $d (Input) con el DSL ---
my @cases = (
  [ 'Conv+b -> relu (fusionada)', [1,8,8,3], sub { my ($D,$d) = @_;
      $D->Activation($D->Convolution($d, name=>'c1', kernel=>[3,3], num_filter=>4, pad=>'SAME'), name=>'a1') } ],
  [ 'Conv -> IN -> relu (fusionada)', [1,8,8,3], sub { my ($D,$d) = @_;
      my $c = $D->Convolution($d, name=>'c1', kernel=>[3,3], num_filter=>4, pad=>'SAME');
      $D->Activation($D->InstanceNorm($c, name=>'n1'), name=>'a1') } ],
  [ 'Conv stride 2 SAME -> sigmoid', [1,8,7,3], sub { my ($D,$d) = @_;
      $D->Activation($D->Convolution($d, name=>'c1', kernel=>[3,3], num_filter=>4, stride=>[2,2], pad=>'SAME'),
                     name=>'a1', act_type=>'sigmoid') } ],
  [ 'IN -> relu -> Conv VALID -> tanh', [1,8,8,3], sub { my ($D,$d) = @_;
      my $a = $D->Activation($D->InstanceNorm($d, name=>'n0'), name=>'a0');
      $D->Activation($D->Convolution($a, name=>'c1', kernel=>[3,3], num_filter=>4, pad=>'VALID'),
                     name=>'a1', act_type=>'tanh') } ],
  [ 'ResBlock con salto, N=2', [2,6,6,3], sub { my ($D,$d) = @_;
      my $e  = $D->Convolution($d, name=>'e1', kernel=>[3,3], num_filter=>4, pad=>'SAME');
      $e     = $D->Activation($D->InstanceNorm($e, name=>'e1_in'), name=>'e1_r');
      my $c1 = $D->Convolution($e, name=>'rb_c1', kernel=>[3,3], num_filter=>4, pad=>'SAME');
      my $a1 = $D->Activation($D->InstanceNorm($c1, name=>'rb_in1'), name=>'rb_r1');
      my $c2 = $D->Convolution($a1, name=>'rb_c2', kernel=>[3,3], num_filter=>4, pad=>'SAME');
      my $i2 = $D->InstanceNorm($c2, name=>'rb_in2');
      $D->Activation($D->ElemwiseAdd($e, $i2, name=>'rb_add'), name=>'rb_out') } ],
  [ 'U-Net: Conv s2 + Deconv nativa + Concat', [1,8,8,2], sub { my ($D,$d) = @_;
      my $e  = $D->Activation($D->Convolution($d, name=>'e1', kernel=>[3,3], num_filter=>3, pad=>'SAME'), name=>'e1_r');
      my $b  = $D->Activation($D->Convolution($e, name=>'b1', kernel=>[3,3], num_filter=>4, stride=>[2,2], pad=>'SAME'), name=>'b1_r');
      my $u  = $D->Deconvolution($b, name=>'up', kernel=>[4,4], num_filter=>3, stride=>[2,2], pad=>'SAME', impl=>'native');
      my $cc = $D->ConcatCh($e, $u, name=>'cat');
      $D->Convolution($cc, name=>'out', kernel=>[3,3], num_filter=>2, pad=>'SAME') } ],
  [ 'U-Net: Conv -> MaxPool -> Conv -> UpSampling2x -> Concat (salto), N=2', [2,8,8,2], sub { my ($D,$d) = @_;
      my $e = $D->Activation($D->Convolution($d, name=>'e1', kernel=>[3,3], num_filter=>3, pad=>'SAME'), name=>'e1_r');
      my $p = $D->Pooling($e, name=>'p1', pool_type=>'max', kernel=>[2,2]);
      my $b = $D->Activation($D->Convolution($p, name=>'b1', kernel=>[3,3], num_filter=>4, pad=>'SAME'), name=>'b1_r');
      my $u = $D->UpSampling2x($b, name=>'up');
      $D->Convolution($D->ConcatCh($e, $u, name=>'cat'), name=>'out', kernel=>[3,3], num_filter=>2, pad=>'SAME') } ],
  [ 'ZeroPadding -> Conv VALID -> Cropping asimétrico -> Conv, N=2', [2,5,6,2], sub { my ($D,$d) = @_;
      my $z = $D->PadCrop2D($d, name=>'zp', top=>-1, left=>-2, OH=>8, OW=>9);
      my $c = $D->Activation($D->Convolution($z, name=>'c1', kernel=>[3,3], num_filter=>3, pad=>'VALID'), name=>'a1', act_type=>'tanh');
      my $r = $D->PadCrop2D($c, name=>'cr', top=>1, left=>0, OH=>4, OW=>6);
      $D->Convolution($r, name=>'c2', kernel=>[3,3], num_filter=>2, pad=>'SAME') } ],
  [ 'Deconv emulada (upsample2x + conv)', [1,4,4,3], sub { my ($D,$d) = @_;
      my $u = $D->Deconvolution($d, name=>'up', kernel=>[4,4], num_filter=>2, stride=>[2,2], pad=>'SAME');
      $D->Convolution($u, name=>'out', kernel=>[3,3], num_filter=>2, pad=>'SAME') } ],
  [ 'MLP: Conv -> Flatten -> FC+relu -> FC, N=2', [2,4,4,3], sub { my ($D,$d) = @_;
      my $c = $D->Activation($D->Convolution($d, name=>'c1', kernel=>[3,3], num_filter=>4, pad=>'SAME'), name=>'a1');
      my $h = $D->Activation($D->FullyConnected($D->Flatten($c, name=>'flat'), name=>'fc1', num_hidden=>6), name=>'a2');
      $D->FullyConnected($h, name=>'fc2', num_hidden=>3) } ],
  [ 'FC aplana sola + tanh + Reshape -> Conv', [1,4,4,2], sub { my ($D,$d) = @_;
      my $f = $D->Activation($D->FullyConnected($d, name=>'fc1', num_hidden=>8), name=>'a1', act_type=>'tanh');
      $D->Convolution($D->Reshape($f, name=>'rs', shape=>[2,2,2]), name=>'c2', kernel=>[3,3], num_filter=>2, pad=>'SAME') } ],
  [ 'FC por píxel (flatten=>0) + sigmoid', [1,3,3,4], sub { my ($D,$d) = @_;
      $D->Activation($D->FullyConnected($d, name=>'fc1', num_hidden=>5, flatten=>0), name=>'a1', act_type=>'sigmoid') } ],
  [ 'Conv+relu -> MaxPool 2x2, N=2', [2,6,6,3], sub { my ($D,$d) = @_;
      my $c = $D->Activation($D->Convolution($d, name=>'c1', kernel=>[3,3], num_filter=>4, pad=>'SAME'), name=>'a1');
      $D->Pooling($c, name=>'p1', pool_type=>'max', kernel=>[2,2]) } ],
  [ 'Conv -> AvgPool 3x3 s2 SAME -> Conv', [1,7,7,2], sub { my ($D,$d) = @_;
      my $c = $D->Convolution($d, name=>'c1', kernel=>[3,3], num_filter=>3, pad=>'SAME');
      my $p = $D->Pooling($c, name=>'p1', pool_type=>'avg', kernel=>[3,3], stride=>[2,2], pad=>'SAME');
      $D->Convolution($p, name=>'c2', kernel=>[3,3], num_filter=>2, pad=>'SAME') } ],
  [ 'MaxPool 3x3 s2 SAME -> global avg -> FC', [2,5,5,3], sub { my ($D,$d) = @_;
      my $p = $D->Pooling($d, name=>'p1', pool_type=>'max', kernel=>[3,3], stride=>[2,2], pad=>'SAME');
      my $g = $D->Pooling($D->Convolution($p, name=>'c1', kernel=>[1,1], num_filter=>4), name=>'gap', pool_type=>'avg', global_pool=>1);
      $D->FullyConnected($g, name=>'fc', num_hidden=>2) } ],
  [ 'FC -> softmax (por canales), N=3', [3,2,2,2], sub { my ($D,$d) = @_;
      $D->Activation($D->FullyConnected($d, name=>'fc', num_hidden=>4), name=>'sm', act_type=>'softmax') } ],
);

sub make_model {
    my ($xs, $build) = @_;
    my $G = AI::Telar::Graph->new;
    my $D = AI::Telar::DSL->new($G);
    my $d = $G->Input(name=>'data', shape=>$xs);
    $build->($D, $d);
    my $m = AI::Telar::Module->new(graph=>$G, context=>$ctx);
    $m->bind(data_shapes=>[['data',$xs]], for_training=>1);
    # bias/beta/gamma no triviales para que sus gradientes cuenten
    for my $name (sort keys %{ $G->{params} }) {
        my $role = $G->{params}{$name}{role} // '';
        my $n = numel($m->{params}{$name}->shape);
        $m->set_param($name, [ map { 0.3*(2*rand()-1) } 1..$n ])   if $role eq 'bias' || $role eq 'beta';
        $m->set_param($name, [ map { 1 + 0.3*(2*rand()-1) } 1..$n ]) if $role eq 'gamma';
    }
    return $m;
}

sub loss { my ($m, $x, $xs, $R) = @_;
    my $y = $m->forward({ data => T($x, $xs) })->to_array_flat;
    return dot($y, $R);
}

# L y la "firma" de todas las relu (qué activaciones son > 0) en un punto
sub eval_point { my ($m, $x, $xs, $R) = @_;
    my $L = dot($m->forward({ data => T($x, $xs) }, is_train=>1)->to_array_flat, $R);
    my $t = $m->{_tape};
    my @ids = map { $_->{id} } grep {
        (($_->{type} eq 'Activation') && (($_->{_act} // 'relu') eq 'relu')) || ($t->{fuse}{$_->{id}}{relu})
    } @{ $m->{graph}{nodes} };
    my %v = map { ($m->{_id2node}{$_}{name} // $_) => $t->{vals}{$_}->to_array_flat } @ids;
    my $sig = join '|', map { join '', map { $_ > 0 ? 1 : 0 } @{ $v{$_} } } sort keys %v;
    # max pooling: qué posición gana cada ventana (si cambia entre +h y -h, el max no es derivable ahí)
    for my $pn (grep { $_->{type} eq 'Pooling' && $_->{_pool}{mode} eq 'max' } @{ $m->{graph}{nodes} }) {
        my $xin = $t->{vals}{ $pn->{inputs}[0] };
        my ($xv, $xs, $p) = ($xin->to_array_flat, $xin->shape, $pn->{_pool});
        my ($N, $H, $W, $C) = @$xs;
        my ($OH, $OW, $pT, $pL) = AI::Telar::Backward::pool_geom($p->{padding}, $H, $W, @{ $p->{kernel} }, @{ $p->{stride} });
        my $win = AI::Telar::Backward::_pool_windows($H, $W, $OH, $OW, @{ $p->{kernel} }, @{ $p->{stride} }, $pT, $pL);
        my @am;
        for my $n (0..$N-1) { for my $wd (@$win) { for my $c (0..$C-1) {
            my @ix = map { (($n*$H + $_->[0])*$W + $_->[1])*$C + $c } @{ $wd->[2] };
            my $b = 0; for (1..$#ix) { $b = $_ if $xv->[$ix[$_]] > $xv->[$ix[$b]] }
            push @am, $b;
        } } }
        $sig .= '|' . join('', @am);
    }
    delete $m->{_tape};
    return ($L, $sig, \%v);
}

# derivada direccional numérica; si alguna relu cambia de lado entre +h y -h, achica h
# $at->($t) deja el modelo en θ + t·v y devuelve la entrada x a usar
sub num_dir { my ($m, $at, $xs, $R) = @_;
    my $h = 2e-3;
    my @flip;
    my ($L0, $s0) = eval_point($m, $at->(0), $xs, $R);
    for my $try (1..3) {
        my ($Lp, $sp, $vp) = eval_point($m, $at->($h),  $xs, $R);
        my ($Lm, $sm, $vm) = eval_point($m, $at->(-$h), $xs, $R);
        return (($Lp-$Lm)/(2*$h), $h, 1) if $sp eq $sm;
        # una relu en el quiebre: diferencia hacia el lado con la misma máscara que el punto base
        # (es la que representa el gradiente analítico, que usa la máscara en θ)
        return (($Lp-$L0)/$h, $h, 1) if $sp eq $s0;
        return (($L0-$Lm)/$h, $h, 1) if $sm eq $s0;
        @flip = ();   # qué activaciones cambian de lado entre +h y -h
        for my $nm (sort keys %$vp) {
            for my $k (0..$#{ $vp->{$nm} }) {
                my ($a, $b) = ($vp->{$nm}[$k], $vm->{$nm}[$k]);
                push @flip, sprintf("%s[%d]: y(+h)=%.3e y(-h)=%.3e", $nm, $k, $a, $b) if ($a > 0) != ($b > 0);
            }
        }
        $h /= 4;
    }
    return (undef, $h, 0, \@flip);   # alguna relu queda pegada a 0 en esta dirección
}

# grad·v vs numérico; si la dirección v no da relu estables, se sortea otra (hasta 3)
sub check_dir { my ($tag, $g, $nv, $m, $at_v, $xs, $R) = @_;
    for my $k (1..3) {
        my $v = rnd($nv);
        my ($num, $hu, $st, $flip) = num_dir($m, sub { $at_v->($v, $_[0]) }, $xs, $R);
        unless ($st) { diag "$tag, dirección $k, h=".sprintf('%.1e',$hu*4).": $_" for @$flip; next }
        my $ana = dot($g, $v);
        return ok(abs($num-$ana) <= 2e-2*max(abs($num),abs($ana)) + 2e-2, $tag)
            || diag sprintf("analítico=%.6f  numérico=%.6f  h=%.1e", $ana, $num, $hu);
    }
    fail("$tag: 3 direcciones sin relu estables");
}

srand(31);
for my $c (@cases) {
    my ($tag, $xs, $build) = @$c;
    my $m = eval { make_model($xs, $build) };
    if (!$m) { fail("$tag: armar el modelo: $@"); next }

    my $x = rnd(numel($xs));
    my $y = eval { $m->forward({ data => T($x, $xs) }, is_train=>1) };
    if (!$y) { fail("$tag: forward: $@"); next }
    my $R = rnd(numel($y->shape));
    my $grads = eval { $m->backward(out_grads => $R) };          # GPU (fase C)
    if (!$grads) { fail("$tag: backward: $@"); next }
    ok(!$m->{_tape}, "$tag: cinta liberada tras backward");
    my $flat = sub { my $v = shift; Scalar::Util::blessed($v) ? $v->to_array_flat : $v };
    $grads = { map { $_ => $flat->($grads->{$_}) } keys %$grads };
    my $gx_gpu = $flat->($m->{input_grads}{data});

    # GPU = referencia host (fase A)
    $m->forward({ data => T($x, $xs) }, is_train=>1);
    my $gh = $m->backward(out_grads => $R, impl => 'host');
    for my $name (sort keys %$gh) {
        my ($a, $b) = ($grads->{$name}, $gh->{$name});
        # piso absoluto: el bias de una conv seguida de IN tiene gradiente exactamente 0 (IN cancela la media)
        my $sc = max(map { abs } @$b);
        my $md = max map { abs($a->[$_]-$b->[$_]) } 0..$#$b;
        ok($md <= 1e-4*$sc + 1e-5, "$tag: grad $name GPU = host")
            or diag sprintf("max|dif|=%.2e  max|host|=%.2e  max|gpu|=%.2e", $md, $sc, max(map { abs } @$a));
    }
    {
        my $b = $m->{input_grads}{data};
        my $e = (max map { abs($gx_gpu->[$_]-$b->[$_]) } 0..$#$b) / max(1e-6, map { abs } @$b);
        ok($e <= 1e-4, "$tag: grad entrada GPU = host") or diag sprintf("err rel=%.2e", $e);
    }
    $m->{input_grads}{data} = $gx_gpu;

    is_deeply([ sort keys %$grads ], [ sort keys %{ $m->{params} } ], "$tag: gradiente para cada parámetro");

    # parámetros
    for my $name (sort keys %$grads) {
        my $th0 = $m->{params}{$name}->to_array_flat;
        check_dir("$tag: d/d $name", $grads->{$name}, scalar @$th0, $m, sub { my ($v, $t) = @_;
            $m->set_param($name, [ map { $th0->[$_] + $t*$v->[$_] } 0..$#$th0 ]); $x }, $xs, $R);
        $m->set_param($name, $th0);
    }
    # entrada
    {
        check_dir("$tag: d/d entrada", $m->{input_grads}{data}, scalar @$x, $m,
            sub { my ($v, $t) = @_; [ map { $x->[$_] + $t*$v->[$_] } 0..$#$x ] }, $xs, $R);
    }
}

# forward sin is_train no deja cinta; backward sin cinta muere
{
    my $m = make_model([1,4,4,2], $cases[0][2]);
    $m->forward({ data => T(rnd(32), [1,4,4,2]) });
    ok(!$m->{_tape}, 'forward sin is_train: sin cinta');
    ok(!eval { $m->backward(out_grads => rnd(64)); 1 }, 'backward sin cinta: muere');
}

# SGD baja la pérdida MSE con máscara (alumno aprende a imitar un maestro fijo)
{
    my $xs = [1,8,8,2];
    my $build = sub { my ($D,$d) = @_;
        my $e = $D->Activation($D->Convolution($d, name=>'c1', kernel=>[3,3], num_filter=>4, pad=>'SAME'), name=>'a1');
        $D->Convolution($e, name=>'c2', kernel=>[3,3], num_filter=>2, pad=>'SAME') };
    my $teacher = make_model($xs, $build);
    my $student = make_model($xs, $build);
    my @X = map { rnd(numel($xs)) } 1..4;
    my @Y = map { $teacher->forward({ data => T($_, $xs) })->to_array_flat } @X;
    my $M = [ map { rand() < 0.8 ? 1 : 0 } 1..64 ];
    my $epoch_loss = sub {
        my $L = 0;
        for my $k (0..$#X) {
            my $P = $student->forward({ data => T($X[$k], $xs) })->to_array_flat;
            $L += (AI::Telar::Backward::mse_mask($P, $Y[$k], $M, [1,8,8,2]))[0];
        }
        $L / @X;
    };
    my $L0 = $epoch_loss->();
    for my $step (1..30) {
        my $k = $step % @X;
        my $P = $student->forward({ data => T($X[$k], $xs) }, is_train=>1)->to_array_flat;
        my (undef, $dP) = AI::Telar::Backward::mse_mask($P, $Y[$k], $M, [1,8,8,2]);
        $student->backward(out_grads => $dP);
        $student->update_sgd(lr => 0.05);
    }
    my $L1 = $epoch_loss->();
    # fase A: solo se exige que el update tenga el signo correcto y se aplique (bajar 10x es de la fase B, Adam)
    ok($L1 < 0.8*$L0, sprintf("SGD: la pérdida baja (%.4g -> %.4g)", $L0, $L1));
}

done_testing();
