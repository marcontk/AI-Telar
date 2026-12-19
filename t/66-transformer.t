#!/usr/bin/env perl
# t/66-transformer.t — paso 3b: atención multi-cabeza, bloque transformer, encoder y clasificador.
# Gradientes contra diferencias finitas, causalidad, guardar/cargar y una tarea que exige atención.
use strict; use warnings;
use Test::More;
use PDL;
use Time::HiRes qw(time);
use AI::Telar;
use AI::Telar::Autograd qw(var constant no_grad cross_entropy);
use AI::Telar::Autograd::NN qw(sinusoidal_positions causal_mask);

my $TC = AI::Telar::Backend::tensor_class();
CORE::srand(66); PDL::srandom(66);
my $NN = 'AI::Telar::Autograd::NN';

sub u { my ($lo, $hi, @s) = @_; (random(double, reverse @s) * ($hi - $lo) + $lo) }

# --- utilidades ---
{
    my $pe = sinusoidal_positions(5, 6);
    is("@{[ $pe->dims ]}", "6 5", 'sinusoidal_positions (D, T)');
    ok(abs($pe->at(0, 0)) < 1e-7 && abs($pe->at(1, 0) - 1) < 1e-6, 'posición 0: sin 0 = 0, cos 0 = 1');
    my $cm = causal_mask(3);
    ok($cm->at(0, 0) == 0 && $cm->at(1, 0) < -1e8 && $cm->at(0, 1) == 0, 'causal_mask: fila i ve j <= i');
}

# --- gradcheck respecto de la entrada ---
sub gradcheck {
    my ($name, $f, @in) = @_;
    my $eps = 1e-2;
    my @v = map { var($_->float) } @in;
    my $out = $f->(@v);
    my $Rv = constant((random(double, reverse @{ $out->shape }) * 2 - 1)->float);
    ($out * $Rv)->sum->backward;
    my $evalf = sub { my @p = @_; no_grad { ($f->(map { var($_->float) } @p) * $Rv)->sum->item } };
    my $worst = 0;
    for my $i (0 .. $#in) {
        my $ga = $v[$i]->grad_pdl;
        unless (defined $ga) { fail("$name: sin gradiente"); return }
        $ga = $ga->double->flat;
        for my $j (0 .. $in[$i]->nelem - 1) {
            my @pp = map { $_->copy } @in; my @pm = map { $_->copy } @in;
            $pp[$i]->flat->set($j, $pp[$i]->flat->at($j) + $eps);
            $pm[$i]->flat->set($j, $pm[$i]->flat->at($j) - $eps);
            my $num = ($evalf->(@pp) - $evalf->(@pm)) / (2 * $eps);
            my $err = abs($ga->at($j) - $num) / (abs($ga->at($j)) + abs($num) + 1);
            $worst = $err if $err > $worst;
        }
    }
    ok($worst < 5e-3, "gradcheck $name") or diag("error relativo máximo $worst");
}

# --- gradcheck respecto de un parámetro de la capa ---
sub gradcheck_param {
    my ($name, $p, $f) = @_;
    my $eps = 1e-2;
    my $out = $f->();
    my $Rv = constant((random(double, reverse @{ $out->shape }) * 2 - 1)->float);
    $p->zero_grad;
    ($out * $Rv)->sum->backward;
    my $ga = $p->grad_pdl->double->flat;
    my $base = $p->pdl->double;
    my $set = sub { $p->set_data($TC->from_pdl_packed($_[0]->float, $p->tensor->{context}, $p->shape)) };
    my $worst = 0;
    for my $j (0 .. $base->nelem - 1) {
        my ($pp, $pm) = ($base->copy, $base->copy);
        $pp->flat->set($j, $base->flat->at($j) + $eps);
        $pm->flat->set($j, $base->flat->at($j) - $eps);
        $set->($pp); my $lp = no_grad { ($f->() * $Rv)->sum->item };
        $set->($pm); my $lm = no_grad { ($f->() * $Rv)->sum->item };
        my $num = ($lp - $lm) / (2 * $eps);
        my $err = abs($ga->at($j) - $num) / (abs($ga->at($j)) + abs($num) + 1);
        $worst = $err if $err > $worst;
    }
    $set->($base);
    ok($worst < 5e-3, "gradcheck $name") or diag("error relativo máximo $worst");
}

{
    my $mha = "${NN}::MultiHeadAttention"->new(4, 2);
    gradcheck('MHA [2,3,4] H=2 (x)', sub { $mha->forward($_[0]) }, u(-1, 1, 2, 3, 4));
    my $mhc = "${NN}::MultiHeadAttention"->new(4, 2, causal => 1);
    gradcheck('MHA causal (x)', sub { $mhc->forward($_[0]) }, u(-1, 1, 2, 3, 4));
    my $x = var(u(-1, 1, 2, 3, 4)->float, requires_grad => 0);
    gradcheck_param('MHA W_q', $mhc->{children}{q}{params}{weight}, sub { $mhc->forward($x) });
    gradcheck_param('MHA W_v', $mhc->{children}{v}{params}{weight}, sub { $mhc->forward($x) });

    my $blk = "${NN}::TransformerBlock"->new(4, 2, mlp_ratio => 2);
    gradcheck('TransformerBlock (x)', sub { $blk->forward($_[0]) }, u(-1, 1, 2, 3, 4));
    gradcheck_param('TransformerBlock LN1 gamma', $blk->{children}{ln1}{params}{gamma}, sub { $blk->forward($x) });
    gradcheck_param('TransformerBlock fc1 W', $blk->{children}{fc1}{params}{weight}, sub { $blk->forward($x) });

    # máscara de relleno [B,1,1,T]: la segunda secuencia ignora su última posición
    my $pad = zeroes(float, 3, 1, 1, 2); $pad->slice('2,0,0,1') .= -1e9;
    gradcheck('MHA con máscara de relleno', sub { $mha->forward($_[0], mask => $pad) }, u(-1, 1, 2, 3, 4));
}

# --- causalidad del encoder ---
{
    my $enc = "${NN}::TransformerEncoder"->new(vocab => 5, dim => 8, heads => 2, layers => 2, causal => 1);
    $enc->eval;
    my $t1 = pdl(long, [[1, 2, 3, 4, 0]]);           # (T=5, B=1)
    my $t2 = pdl(long, [[1, 2, 3, 4, 4]]);           # solo cambia el último token
    my ($h1, $h2) = map { my $t = $_; no_grad { $enc->forward($t) }->pdl } $t1, $t2;
    ok(max(abs($h1->slice(':,0:3') - $h2->slice(':,0:3'))) < 1e-6, 'causal: las posiciones previas no ven el futuro');
    ok(max(abs($h1->slice(':,4') - $h2->slice(':,4'))) > 1e-3, 'causal: la última posición sí cambia');
    my $encl = "${NN}::TransformerEncoder"->new(vocab => 5, dim => 8, heads => 2, layers => 1, positions => 'learned', max_len => 16);
    is("@{ $encl->forward($t1)->shape }", "1 5 8", 'posiciones aprendidas: [B, T, D]');
}

# --- guardar / cargar ---
{
    my $m1 = "${NN}::SequenceClassifier"->new(vocab => 4, dim => 8, heads => 2, layers => 1, num_classes => 3);
    my $m2 = "${NN}::SequenceClassifier"->new(vocab => 4, dim => 8, heads => 2, layers => 1, num_classes => 3);
    my $f = "/tmp/mf_t66_$$.params";
    my $n = $m1->save_params($f);
    is($n, scalar($m1->parameters), "save_params guarda $n tensores");
    $m2->load_params($f);
    unlink $f;
    my $tk = pdl(long, [[0, 1, 2, 3], [3, 2, 1, 0]]);
    $_->eval for $m1, $m2;
    my ($a, $b) = map { my $m = $_; no_grad { $m->forward($tk) }->pdl } $m1, $m2;
    ok(max(abs($a - $b)) < 1e-6, 'load_params reproduce las salidas');
}

# --- tarea que exige atención: ¿el primer token es igual al último? (ADN: A C G T) ---
sub make_data {
    my ($N, $T) = @_;
    my $x = (random($T, $N) * 4)->floor->long;      # (T, N)
    my @y;
    for my $n (0 .. $N - 1) {
        if ($n % 2) { $x->set($T - 1, $n, $x->at(0, $n)) }                          # positivo
        else { $x->set($T - 1, $n, ($x->at(0, $n) + 1 + int rand 3) % 4) }          # negativo
        push @y, $x->at(0, $n) == $x->at($T - 1, $n) ? 1 : 0;
    }
    return ($x, \@y);
}
sub accuracy {
    my ($m, $x, $y) = @_;
    $m->eval;
    my $pred = (no_grad { $m->forward($x) })->pdl->maximum_ind;
    $m->train;
    return (sum($pred == pdl($y)) / scalar @$y);
}
sub fit {   # $opt y $off opcionales: continuar un entrenamiento (mismo optimizador, mismo recorrido)
    my ($m, $x, $y, $steps, $B, $opt, $off) = @_;
    $opt //= AI::Telar::Autograd::Optim->new(params => [ $m->parameters ], type => 'adamw', lr => 3e-3, weight_decay => 0.01);
    $off //= 0;
    my $N = scalar @$y;
    for my $s ($off + 1 .. $off + $steps) {
        my $i0 = (($s - 1) * $B) % $N;
        my $xb = $x->slice(":,$i0:" . ($i0 + $B - 1))->sever;
        my @yb = @$y[ $i0 .. $i0 + $B - 1 ];
        my $loss = cross_entropy($m->forward($xb), \@yb);
        $opt->zero_grad; $loss->backward; $opt->step;
    }
}
{
    my $T = 8;
    my ($xtr, $ytr) = make_data(1024, $T);
    my ($xte, $yte) = make_data(512, $T);

    # transformer
    my $tf = "${NN}::SequenceClassifier"->new(vocab => 4, dim => 32, heads => 4, layers => 2, num_classes => 2);
    my $t0 = time;
    my ($acc, $steps) = (0, 0);
    my $opt = AI::Telar::Autograd::Optim->new(params => [ $tf->parameters ], type => 'adamw', lr => 3e-3, weight_decay => 0.01);
    while ($steps < 2000 && $acc <= 0.9) {           # tandas de 250 pasos hasta superar 90 % en test
        fit($tf, $xtr, $ytr, 250, 64, $opt, $steps);
        $steps += 250;
        $acc = accuracy($tf, $xte, $yte);
        diag(sprintf("  transformer, %4d pasos: exactitud en test %.3f", $steps, $acc));
    }
    my $dt = time - $t0;
    diag(sprintf("transformer: %d parámetros, %d pasos en %.1f s (%.1f ms/paso)",
                 $tf->num_params, $steps, $dt, 1000 * $dt / $steps));
    ok($acc > 0.9, sprintf('transformer resuelve primero == último (%.3f en %d pasos)', $acc, $steps));

    # línea base sin atención: embedding + posiciones + media + MLP
    my $base = bless {}, "${NN}::Module"; $base->_init;
    $base->add_child(emb => "${NN}::Embedding"->new(4, 32));
    $base->add_child(fc1 => "${NN}::Linear"->new(32, 64));
    $base->add_child(fc2 => "${NN}::Linear"->new(64, 2));
    my $pe = constant(sinusoidal_positions($T, 32));
    no strict 'refs';
    local *{"${NN}::Module::forward"} = sub {
        my ($s, $x) = @_; my $c = $s->{children};
        $c->{fc2}->forward($c->{fc1}->forward(($c->{emb}->forward($x) + $pe)->mean(axis => 1))->gelu);
    };
    fit($base, $xtr, $ytr, 400, 64);
    my $accb = accuracy($base, $xte, $yte);
    diag(sprintf("línea base sin atención: exactitud en test %.3f", $accb));
    ok($accb < 0.75, sprintf('sin atención no lo resuelve (%.3f)', $accb));
}

done_testing;
