#!/usr/bin/env perl
# t/75-autograd-conv1d.t — conv1d / pool1d del autograd y la capa NN::Conv1D:
# forward contra una referencia en Perl, gradientes numéricos (valid / same / causal, stride, dilatación),
# y un modelo Conv1D que aprende a detectar el motivo TATA.
use strict; use warnings;
use Test::More;
use PDL;
use AI::Telar;
use AI::Telar::Autograd qw(var constant no_grad cross_entropy);
use AI::Telar::Autograd::NN;

CORE::srand(75); PDL::srandom(75);
sub u { my ($lo, $hi, @s) = @_; (random(double, reverse @s) * ($hi - $lo) + $lo) }   # forma tensor @s

# --- forward contra referencia: x [B, L, C] = PDL (C, L, B); W [K, Ci, Co] = PDL (Co, Ci, K) ---
sub ref1d {
    my ($x, $w, $b, $s, $d, $pad) = @_;
    my ($C, $L, $B) = $x->dims; my ($Co, $Ci, $K) = $w->dims;
    my $ke = ($K - 1) * $d + 1;
    my ($Lo, $pl);
    if    ($pad eq 'VALID')  { ($Lo, $pl) = (int(($L - $ke) / $s) + 1, 0) }
    elsif ($pad eq 'CAUSAL') { ($Lo, $pl) = (int(($L - 1) / $s) + 1, $ke - 1) }
    else { $Lo = int(($L + $s - 1) / $s); my $t = ($Lo - 1) * $s + $ke - $L; $t = 0 if $t < 0; $pl = int($t / 2) }
    my $y = zeroes(double, $Co, $Lo, $B);
    for my $n (0 .. $B - 1) { for my $o (0 .. $Lo - 1) {
        my $acc = $b->copy;
        for my $j (0 .. $K - 1) { my $t = $o * $s + $j * $d - $pl; next if $t < 0 || $t >= $L;
            $acc += ($x->slice(":,($t),($n)") x $w->slice(":,:,($j)"))->flat }     # (Ci) · (Co, Ci) -> (Co)
        $y->slice(":,($o),($n)") .= $acc;
    } }
    return $y;
}

my @cfg = ([3, 1, 1, 'VALID'], [3, 1, 1, 'SAME'], [4, 2, 1, 'SAME'], [3, 1, 2, 'SAME'], [3, 1, 1, 'CAUSAL'], [2, 1, 3, 'CAUSAL']);
for my $c (@cfg) {
    my ($K, $s, $d, $pad) = @$c;
    my ($xp, $wp, $bp) = (u(-1, 1, 2, 9, 3), u(-0.5, 0.5, $K, 3, 4), u(-0.2, 0.2, 4));
    my $y = no_grad { var($xp->float)->conv1d(var($wp->float), var($bp->float), stride => $s, dilation => $d, padding => $pad) };
    my $r = ref1d($xp, $wp, $bp, $s, $d, $pad);
    my $name = "conv1d K=$K s=$s d=$d $pad";
    is("@{ $y->shape }", join(' ', reverse $r->dims), "$name: forma [B, L', Co]");
    ok(max(abs($y->pdl - $r)) < 1e-4, "$name: forward") or diag('error ' . max(abs($y->pdl - $r)));
}

# --- gradientes numéricos (como t/66) ---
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
for my $c (@cfg) {
    my ($K, $s, $d, $pad) = @$c;
    gradcheck("conv1d K=$K s=$s d=$d $pad (x, W, b)",
              sub { $_[0]->conv1d($_[1], $_[2], stride => $s, dilation => $d, padding => $pad) },
              u(-1, 1, 2, 7, 3), u(-0.5, 0.5, $K, 3, 2), u(-0.2, 0.2, 2));
}
gradcheck('pool1d max k=2',     sub { $_[0]->pool1d(mode => 'max', kernel => 2) }, u(-1, 1, 2, 8, 3));
gradcheck('pool1d avg k=3 s=1', sub { $_[0]->pool1d(mode => 'avg', kernel => 3, stride => 1) }, u(-1, 1, 2, 8, 3));

# --- causal: la salida en t no ve entradas posteriores ---
{
    my $x1 = u(-1, 1, 1, 10, 2); my $x2 = $x1->copy; $x2->slice(':,6:,:') .= 3;
    my $w = var(u(-1, 1, 3, 2, 2)->float);
    my ($a, $b) = map { my $x = $_; (no_grad { var($x->float)->conv1d($w, undef, padding => 'CAUSAL', dilation => 2) })->pdl } $x1, $x2;
    ok(max(abs($a->slice(':,0:5') - $b->slice(':,0:5'))) < 1e-6 && max(abs($a->slice(':,6:') - $b->slice(':,6:'))) > 1e-3,
       'conv1d causal: t < 6 no ve el cambio en t >= 6');
}

# --- NN::Conv1D detecta TATA ---
{
    my ($T, $N) = (32, 1024);
    my @M = (3, 0, 3, 0);
    my $has = sub { my $q = shift; for my $i (0 .. $#$q - 3) { return 1 if "@$q[$i .. $i + 3]" eq "@M" } 0 };
    my $datos = sub {
        my ($n) = @_; my (@seq, @y);
        while (@seq < $n) {
            my $c = @seq % 2; my @q = map { int rand 4 } 1 .. $T;
            if ($c) { my $i = int rand($T - 3); @q[$i .. $i + 3] = @M }
            next if $has->(\@q) != $c;
            push @seq, \@q; push @y, $c;
        }
        my $idx = long(\@seq);                                           # (T, N)
        my $oh  = zeroes(float, 4, $T, $n);                               # tensor [N, T, 4]
        $oh->slice("($_),:,:") .= ($idx == $_) for 0 .. 3;
        return ($oh, \@y);
    };
    my ($xtr, $ytr) = $datos->($N);
    my ($xte, $yte) = $datos->(512);
    my $conv = AI::Telar::Autograd::NN::Conv1D->new(4, 16, 4, padding => 'same');
    my $fc   = AI::Telar::Autograd::NN::Linear->new(16, 2);
    my $net  = sub { $fc->forward($conv->forward($_[0])->relu->max(axis => 1)) };   # máximo sobre la secuencia
    my $opt  = AI::Telar::Autograd::Optim->new(params => [ $conv->parameters, $fc->parameters ], type => 'adam', lr => 1e-2);
    for my $ep (1 .. 6) {
        for (my $i = 0; $i < $N; $i += 64) {
            my $xb = constant($xtr->slice(":,:,$i:" . ($i + 63))->sever);
            my $loss = cross_entropy($net->($xb), [ @$ytr[ $i .. $i + 63 ] ]);
            $opt->zero_grad; $loss->backward; $opt->step;
        }
    }
    my $pred = (no_grad { $net->(constant($xte)) })->pdl->maximum_ind;
    my $acc  = avg(($pred == pdl($yte))->float);
    ok($acc > 0.95, sprintf('NN::Conv1D + máximo detecta TATA: %.3f en test', $acc));
}

done_testing;
