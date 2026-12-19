#!/usr/bin/env perl
# t/90-bio.t — AI::Telar::Bio (2026-12-08): secuencias a tensores con o sin BioPerl. one_hot (ADN, ARN, proteína,
# letras ambiguas, relleno, recorte), seq_ids (bases y k-meros, vocabulario), complemento reverso, lectura de FASTA
# en Perl puro (también .gz), objetos con ->seq, from_seqio con BioPerl (o su mensaje si falta) y una Conv1D que
# aprende a reconocer un motivo.
use strict; use warnings;
use Test::More;
use File::Temp qw(tempdir);
use PDL;
use AI::Telar::Bio qw(one_hot seq_ids from_fasta from_seqio reverse_complement alphabet);
use AI::Telar::Peras qw(:all);

CORE::srand(90); PDL::srandom(90); set_random_seed(90);
my $dir = tempdir(CLEANUP => 1);

# 1. one_hot
my $X = one_hot([ 'ACGTN', 'gat' ], alphabet => 'dna');
is("@{[ $X->dims ]}", '2 5 4', 'one_hot ADN: (N, L, 4), L = la más larga');
is_deeply([ map { [ $X->slice("(0),($_),:")->list ] } 0 .. 4 ], [ [1,0,0,0], [0,1,0,0], [0,0,1,0], [0,0,0,1], [0,0,0,0] ],
          'A C G T y N (ambigua) como vector cero');
is_deeply([ map { [ $X->slice("(1),($_),:")->list ] } 0 .. 4 ], [ [0,0,1,0], [1,0,0,0], [0,0,0,1], [0,0,0,0], [0,0,0,0] ],
          'minúsculas y relleno al final con ceros');
is_deeply([ one_hot([ 'ACGU' ], alphabet => 'rna')->slice('(0),(3),:')->list ], [ 0, 0, 0, 1 ], 'ARN: U');
is_deeply([ one_hot([ 'ACGU' ], alphabet => 'dna')->slice('(0),(3),:')->list ], [ 0, 0, 0, 1 ], 'ADN: U se lee como T');
is((one_hot([ 'MKV' ], alphabet => 'protein')->dims)[2], 20, 'proteína: 20 aminoácidos');
my $c = one_hot([ 'AAAACCCC' ], length => 4, trim => 'center');
is_deeply([ map { $c->slice("(0),($_),:")->list } 0 .. 3 ], [ 1,0,0,0, 1,0,0,0, 0,1,0,0, 0,1,0,0 ], 'recorte al centro');
is_deeply([ one_hot([ 'AAAACCCC' ], length => 2, trim => 'start')->slice('(0),:,(1)')->list ], [ 1, 1 ], 'recorte dejando el final');
ok(!eval { one_hot([ 'ACGT' ], alphabet => 'klingon'); 1 }, 'alfabeto desconocido: error');

# 2. seq_ids
my ($I, $v) = seq_ids([ 'ACGT', 'GN' ], alphabet => 'dna');
is_deeply([ [ $I->slice('(0),:')->list ], [ $I->slice('(1),:')->list ] ], [ [ 2, 3, 4, 5 ], [ 4, 1, 0, 0 ] ],
          'seq_ids k = 1: bases desde 2, desconocida 1, relleno 0');
my ($K, $voc) = seq_ids([ 'ACGTA' ], k => 3);
is(scalar keys %$voc, 4**3 + 2, 'vocabulario de 3-meros: 4^3 + relleno + desconocido');
is_deeply([ $K->list ], [ map { $voc->{$_} } qw(ACG CGT GTA) ], 'seq_ids k = 3 con stride 1');
is_deeply([ scalar(seq_ids([ 'ACGTAC' ], k => 3, stride => 3))->list ], [ map { $voc->{$_} } qw(ACG TAC) ], 'stride 3: codones');

# 3. complemento reverso
is(reverse_complement('AACGTn'), 'nACGTT', 'complemento reverso, conserva minúsculas');
is(reverse_complement('ACGU', rna => 1), 'ACGU', 'ARN');

# 4. FASTA en Perl puro, también comprimido; objetos con ->seq
open my $fh, '>', "$dir/s.fa" or die $!; print $fh ">uno primera\nACGT\nAC\n>dos\nGGG\n"; close $fh;
my @f = from_fasta("$dir/s.fa");
is_deeply([ map { [ @{$_}{qw(id desc seq)} ] } @f ], [ [ 'uno', 'primera', 'ACGTAC' ], [ 'dos', '', 'GGG' ] ], 'from_fasta');
require IO::Compress::Gzip; IO::Compress::Gzip::gzip("$dir/s.fa" => "$dir/s.fa.gz") or die;
is(scalar(from_fasta("$dir/s.fa.gz")), 2, 'from_fasta .gz');
{ package Secuencia; sub new { bless { s => $_[1] }, $_[0] } sub seq { $_[0]{s} } }
is_deeply([ one_hot([ Secuencia->new('T') ])->list ], [ 0, 0, 0, 1 ], 'cualquier objeto con ->seq');

# 5. BioPerl, si está
SKIP: {
    unless (eval { require Bio::SeqIO; 1 }) {
        ok(!eval { from_seqio("$dir/s.fa"); 1 } && $@ =~ /BioPerl/, 'sin BioPerl: from_seqio da un mensaje claro');
        skip 'BioPerl no está instalado', 2;
    }
    my @b = from_seqio("$dir/s.fa", format => 'fasta');
    ok($b[0]->isa('Bio::Seq') && $b[0]->display_id eq 'uno', 'from_seqio: objetos Bio::Seq');
    my $oh = one_hot(\@b);
    is("@{[ $oh->dims ]}", '2 6 4', 'one_hot de objetos Bio::Seq');
    is_deeply([ $oh->slice('(1),(0),:')->list ], [ 0, 0, 1, 0 ], 'la segunda secuencia empieza con G');
}

# 6. Conv1D aprende a reconocer un motivo (GATA) en secuencias al azar
{
    my @b = split //, 'ACGT';
    my (@s, @y);
    for my $i (0 .. 255) {
        my $t = join '', map { $b[ int rand 4 ] } 1 .. 40;
        $t =~ s/GATA/GTTA/g;
        if ($i % 2) { substr($t, int(rand 36), 4) = 'GATA' }
        push @s, $t; push @y, $i % 2;
    }
    my $Xs = one_hot(\@s);
    my $in = Input(shape => [ 40, 4 ]);
    my $m = Model(inputs => $in, outputs => Dense(1, activation => 'sigmoid')->(GlobalMaxPooling1D()->(Conv1D(8, 4, activation => 'relu')->($in))));
    $m->compile(optimizer => Adam(learning_rate => 1e-2), loss => 'binary_crossentropy');
    my $h = $m->fit($Xs, pdl(\@y)->float->dummy(1, 1), batch_size => 32, epochs => 30, verbose => 0)->history;
    my $acc = ((($m->predict($Xs) > 0.5)->flat == pdl(\@y))->sum) / 256;
    ok($acc > 0.95, sprintf('Conv1D sobre one_hot reconoce el motivo GATA (exactitud %.3f)', $acc));
}

done_testing;
