#!/usr/bin/env perl
# t/74-conv1d-peras.t — capas 1D de Peras sobre secuencias (L, C): Conv1D (valid / same / causal, stride,
# dilatación), MaxPooling1D, AveragePooling1D, GlobalMax/AveragePooling1D; datos PDL (N, L, C);
# guardar y cargar; y un clasificador de motivos de ADN que aprende.
use strict; use warnings;
use Test::More;
use PDL;
use AI::Telar::Peras qw(:all);

set_random_seed(74); CORE::srand(74);

# referencia de Conv1D: x PDL (N, L, C) [x->at(n, t, c)], W [1, k, C, F] plano, b [F]
sub conv1d_ref {
    my ($x, $w, $b, $k, $F, $s, $d, $pad) = @_;
    my ($N, $L, $C) = $x->dims;
    my $ke = ($k - 1) * $d + 1;
    my ($Lo, $pl);
    if    ($pad eq 'valid')  { ($Lo, $pl) = (int(($L - $ke) / $s) + 1, 0) }
    elsif ($pad eq 'causal') { ($Lo, $pl) = (int(($L + $ke - 1 - $ke) / $s) + 1, $ke - 1) }
    else { $Lo = int(($L + $s - 1) / $s); my $t = ($Lo - 1) * $s + $ke - $L; $t = 0 if $t < 0; $pl = int($t / 2) }
    my $y = zeroes(double, $N, $Lo, $F);
    for my $n (0 .. $N - 1) { for my $o (0 .. $Lo - 1) { for my $f (0 .. $F - 1) {
        my $acc = $b->[$f];
        for my $j (0 .. $k - 1) { my $t = $o * $s + $j * $d - $pl; next if $t < 0 || $t >= $L;
            $acc += $x->at($n, $t, $_) * $w->[($j * $C + $_) * $F + $f] for 0 .. $C - 1 }
        $y->set($n, $o, $f, $acc);
    } } }
    return $y;
}

# --- Conv1D contra la referencia ---
my ($N, $L, $C) = (3, 20, 4);
my $x = random(float, $N, $L, $C) * 2 - 1;
for my $cfg ([3, 1, 1, 'valid'], [5, 1, 1, 'same'], [4, 2, 1, 'same'], [3, 1, 2, 'same'], [3, 1, 1, 'causal'], [3, 1, 2, 'causal'], [8, 3, 1, 'valid']) {
    my ($k, $s, $d, $pad) = @$cfg;
    my $F = 6;
    my $inp = Input(shape => [$L, $C]);
    my $out = Conv1D($F, $k, strides => $s, dilation_rate => $d, padding => $pad, name => 'c')->($inp);
    my $m = Model(inputs => $inp, outputs => $out);
    my $y = $m->predict($x, batch_size => 4);
    my $w = $m->module->{params}{c_W}->to_array_flat;
    my $b = $m->module->{params}{c_b}->to_array_flat;
    my $r = conv1d_ref($x, $w, $b, $k, $F, $s, $d, $pad);
    my $name = "Conv1D k=$k s=$s d=$d $pad";
    is("@{[ $y->dims ]}", "@{[ $r->dims ]}", "$name: forma (N, L', F) = (@{[ $r->dims ]})");
    is("@{ $out->shape }", join(' ', ($r->dims)[1, 2]), "$name: forma simbólica");
    ok(max(abs($y - $r)) < 1e-4, "$name: valores") or diag('max error ' . max(abs($y - $r)));
}

# --- causal: la salida en t no depende de entradas posteriores ---
{
    my $inp = Input(shape => [$L, $C]);
    my $m = Model(inputs => $inp, outputs => Conv1D(2, 4, padding => 'causal', dilation_rate => 2)->($inp));
    my $x2 = $x->copy; $x2->slice(':,12:,:') .= 5;
    my ($a, $b) = map { $m->predict($_, batch_size => 4) } $x, $x2;
    ok(max(abs($a->slice(':,0:11,:') - $b->slice(':,0:11,:'))) < 1e-6, 'causal: t < 12 no ve el cambio en t >= 12');
    ok(max(abs($a->slice(':,12:,:') - $b->slice(':,12:,:'))) > 1e-3, 'causal: t >= 12 sí lo ve');
}

# --- pooling 1D ---
{
    my $inp = Input(shape => [$L, $C]);
    my %ref = (
        MaxPooling1D           => [ sub { MaxPooling1D(2)->($_[0]) },     sub { my $v = $_[0]->copy->reshape($N, 2, $L / 2, $C); $v->xchg(0, 1)->maximum->sever } ],
        AveragePooling1D       => [ sub { AveragePooling1D(4)->($_[0]) }, sub { my $v = $_[0]->copy->reshape($N, 4, $L / 4, $C); $v->xchg(0, 1)->average->sever } ],
        GlobalMaxPooling1D     => [ sub { GlobalMaxPooling1D()->($_[0]) },     sub { $_[0]->xchg(0, 1)->maximum } ],
        GlobalAveragePooling1D => [ sub { GlobalAveragePooling1D()->($_[0]) }, sub { $_[0]->xchg(0, 1)->average } ],
    );
    for my $nm (sort keys %ref) {
        my $m = Model(inputs => $inp, outputs => $ref{$nm}[0]->($inp));
        my $y = eval { $m->predict($x, batch_size => 4) };
        unless (defined $y) { fail("$nm: predict murió: $@"); next }
        my $r = $ref{$nm}[1]->($x);
        ok("@{[ $y->dims ]}" eq "@{[ $r->dims ]}" && max(abs($y - $r)) < 1e-5, "$nm: forma (@{[ $r->dims ]}) y valores")
            or diag("Telar (@{[ $y->dims ]}), ref (@{[ $r->dims ]})");
    }
}

# --- clasificador de motivos de ADN (TATA), one-hot (N, L, 4) ---
{
    my ($T, $Ntr) = (32, 1024);
    my @M = (3, 0, 3, 0);
    my $has = sub { my $s = shift; for my $i (0 .. $#$s - 3) { return 1 if "@$s[$i .. $i + 3]" eq "@M" } 0 };
    my $datos = sub {
        my ($n) = @_; my (@seq, @y);
        while (@seq < $n) {
            my $c = @seq % 2; my @s = map { int rand 4 } 1 .. $T;
            if ($c) { my $i = int rand($T - 3); @s[$i .. $i + 3] = @M }
            next if $has->(\@s) != $c;
            push @seq, \@s; push @y, $c;
        }
        my $idx = long(\@seq)->xchg(0, 1);                          # (N, T)
        my $oh  = zeroes(float, $n, $T, 4);
        $oh->slice(":,:,($_)") .= ($idx == $_) for 0 .. 3;
        return ($oh, pdl(float, \@y));
    };
    my ($xtr, $ytr) = $datos->($Ntr);
    my ($xte, $yte) = $datos->(512);
    my $inp = Input(shape => [$T, 4]);
    my $h   = Conv1D(16, 4, padding => 'same', activation => 'relu')->($inp);
    my $out = Dense(2, activation => 'softmax')->(GlobalMaxPooling1D()->($h));
    my $m = Model(inputs => $inp, outputs => $out);
    $m->compile(optimizer => Adam(learning_rate => 1e-2), loss => 'sparse_categorical_crossentropy', metrics => ['accuracy']);
    $m->fit($xtr, $ytr, batch_size => 64, epochs => 15, verbose => 0);
    my $r = $m->evaluate($xte, $yte, batch_size => 64);
    ok($r->{accuracy} > 0.95, sprintf('Conv1D + GlobalMaxPooling1D detecta TATA: %.3f en test', $r->{accuracy}));

    my $f = "/tmp/xf_t74_$$";
    $m->save($f);
    my $m2 = load_model($f);
    unlink "$f.json", "$f.params";
    my ($p1, $p2) = map { $_->predict($xte->slice('0:63'), batch_size => 64) } $m, $m2;
    ok(max(abs($p1 - $p2)) < 1e-6, 'guardar y cargar un modelo con Conv1D');
}

done_testing;
