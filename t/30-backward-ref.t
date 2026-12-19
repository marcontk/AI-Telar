#!/usr/bin/env perl
# t/30-backward-ref.t
# Backward de referencia en host (AI::Telar::Backward), sin GPU:
#   - mse_mask: valor conocido y gradiente por diferencias finitas (fp64)
#   - adjuntos: <A x, y> = <x, A^T y> para upsample2x y concat por canales
use strict; use warnings;
use Test::More;
use List::Util qw(sum max);
use AI::Telar::Backward;
my $B = 'AI::Telar::Backward';

srand(30);
sub rnd { [ map { 2*rand()-1 } 1..$_[0] ] }
sub dot { my ($a,$b) = @_; sum(map { $a->[$_]*$b->[$_] } 0..$#$a) }

# --- mse_mask: valor conocido ---
{
    # P-T = 1 en todo; M [1,1,2,1] = (1,0); C=2 -> L = (1+1)/(2*1) = 1
    my ($L, $dP) = AI::Telar::Backward::mse_mask([1,1,1,1], [0,0,0,0], [1,0], [1,1,2,2]);
    ok(abs($L-1) < 1e-12, 'mse_mask: valor conocido');
    is_deeply($dP, [1,1,0,0], 'mse_mask: dP = 2*M*(P-T)/den, cero fuera de la máscara');
}

# --- mse_mask: gradiente por diferencias finitas ---
{
    my $ps = [2,3,4,2]; my $n = 2*3*4*2;
    my ($P, $T) = (rnd($n), rnd($n));
    my $M = [ map { rand() < 0.7 ? 1 : 0 } 1..$n/2 ];
    my ($L, $dP) = AI::Telar::Backward::mse_mask($P, $T, $M, $ps);
    my $v = rnd($n); my $h = 1e-6;
    my ($Lp) = AI::Telar::Backward::mse_mask([ map { $P->[$_]+$h*$v->[$_] } 0..$n-1 ], $T, $M, $ps);
    my ($Lm) = AI::Telar::Backward::mse_mask([ map { $P->[$_]-$h*$v->[$_] } 0..$n-1 ], $T, $M, $ps);
    my ($num, $ana) = (($Lp-$Lm)/(2*$h), dot($dP, $v));
    ok(abs($num-$ana) <= 1e-6*max(1,abs($ana)), 'mse_mask: dP ~ diferencias finitas')
        or diag "num=$num ana=$ana";
}

# --- adjunto de upsample2x ---
{
    my $xs = [2,3,2,3]; my $nx = 2*3*2*3;
    my $x = rnd($nx);
    my ($ux) = AI::Telar::Backward::upsample2x($x, $xs);
    my $y = rnd(scalar @$ux);
    my $aty = AI::Telar::Backward::upsample2x_bwd($y, $xs);
    ok(abs(dot($ux,$y) - dot($x,$aty)) < 1e-9, 'upsample2x: <Ux,y> = <x,U^T y>');
}

# --- adjunto de concat por canales ---
{
    my ($sa, $sb) = ([2,2,3,2], [2,2,3,3]);
    my ($a, $b) = (rnd(24), rnd(36));
    my @c;   # forward concat
    for my $p (0..11) { push @c, @{$a}[$p*2..$p*2+1], @{$b}[$p*3..$p*3+2] }
    my $y = rnd(60);
    my ($da, $db) = AI::Telar::Backward::concat_ch_bwd($y, $sa, $sb);
    ok(abs(dot(\@c,$y) - (dot($a,$da)+dot($b,$db))) < 1e-9, 'concat_ch: adjunto');
}

# --- sum_channels ---
is_deeply(AI::Telar::Backward::sum_channels([1,2,3,4,5,6], 3), [5,7,9], 'sum_channels');

done_testing();
