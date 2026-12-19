#!/usr/bin/env perl
# t/89-wordpiece.t — tokenizador WordPiece de BERT (AI::Telar::Text::WordPiece) con un vocabulario chico propio:
# minúsculas y acentos, puntuación, coincidencia más larga primero con "##", [UNK], [CLS]/[SEP] y truncado.
use strict; use warnings; use utf8;
use Test::More;
use File::Temp qw(tempdir);
use AI::Telar::Text::WordPiece;

my $dir = tempdir(CLEANUP => 1);
my @v = ('[PAD]', '[UNK]', '[CLS]', '[SEP]', 'un', '##aff', '##able', 'hello', ',', '!', '.', 'ocean', '##o', 'world', "'", 's', '東');
open my $fh, '>:encoding(UTF-8)', "$dir/vocab.txt" or die $!; print $fh map { "$_\n" } @v; close $fh;
my $t = AI::Telar::Text::WordPiece->new("$dir/vocab.txt");
my %id; @id{@v} = 0 .. $#v;

is($t->vocab_size, scalar @v, 'vocabulario cargado');
is_deeply([ $t->tokenize("Hello, WORLD!") ], [ 'hello', ',', 'world', '!' ], 'minúsculas y puntuación separada');
is_deeply([ $t->tokenize("Océano.") ], [ 'ocean', '##o', '.' ], 'acentos quitados (NFD) y piezas ##');
is_deeply([ $t->tokenize("unaffable") ], [ 'un', '##aff', '##able' ], 'piezas por coincidencia más larga primero');
is_deeply([ $t->tokenize("hellos") ], [ '[UNK]' ], 'si una parte no tiene pieza, toda la palabra es [UNK] (como BERT)');
is_deeply([ $t->tokenize("world's") ], [ 'world', "'", 's' ], 'apóstrofo como puntuación');
is_deeply([ $t->tokenize("hello\x{0007}東") ], [ 'hello', '東' ], 'caracteres de control fuera, ideogramas separados');
is_deeply([ $t->tokenize("xyz") ], [ '[UNK]' ], 'palabra sin piezas: [UNK]');
is_deeply([ $t->encode("hello world") ], [ $id{'[CLS]'}, $id{hello}, $id{world}, $id{'[SEP]'} ], 'encode: [CLS] ... [SEP]');
is_deeply([ $t->encode("hello world hello world", max_length => 4) ], [ $id{'[CLS]'}, $id{hello}, $id{world}, $id{'[SEP]'} ],
          'max_length cuenta los dos especiales');
done_testing;
