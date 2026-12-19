#!/usr/bin/env perl
# t/93-sentence-encoder.t — SentenceEncoder por nombre (2026-12-12): resolución del nombre a la caché, error claro sin
# descarga y búsqueda semántica. Sin red: la parte del modelo usa data/minilm (o el modelo ya en la caché) y se salta si
# no está.
use strict; use warnings;
use Test::More;
use File::Temp qw(tempdir);
use AI::Telar::Text::SentenceEncoder;

# 1. nombres -> repositorio y carpeta de la caché
{
    local $ENV{TELAR_HOME} = '/tmp/telar_home';
    my ($r, $d) = AI::Telar::Text::SentenceEncoder::_resolve('all-MiniLM-L6-v2');
    is($r, 'sentence-transformers/all-MiniLM-L6-v2', 'nombre corto: sentence-transformers/...');
    is($d, '/tmp/telar_home/models/sentence-transformers__all-MiniLM-L6-v2', 'caché en $TELAR_HOME/models');
    ($r) = AI::Telar::Text::SentenceEncoder::_resolve('BAAI/bge-small-en-v1.5');
    is($r, 'BAAI/bge-small-en-v1.5', 'org/nombre se respeta');
    ok(!eval { AI::Telar::Text::SentenceEncoder::_resolve('no existe/../x'); 1 }, 'nombre inválido: error');
}

# 2. sin el modelo y con download => 0: error claro, sin tocar la red
{
    local $ENV{TELAR_HOME} = tempdir(CLEANUP => 1);
    ok(!eval { AI::Telar::Text::SentenceEncoder->new('all-MiniLM-L6-v2', download => 0); 1 }, 'download => 0: no baja');
    like($@, qr/falta .*model\.onnx y download => 0/, 'download => 0: dice qué archivo falta');
}

# 3. búsqueda semántica (con el modelo local)
my ($dir) = grep { -s "$_/model.onnx" && -s "$_/vocab.txt" }
            ('data/minilm', AI::Telar::Text::SentenceEncoder::cache_dir() . '/sentence-transformers__all-MiniLM-L6-v2');
SKIP: {
    skip 'sin data/minilm ni el modelo en la caché', 4 unless $dir;
    my $enc = AI::Telar::Text::SentenceEncoder->new($dir);
    my @docs = ("A man is eating food.", "A man is riding a horse.", "A monkey is playing drums.",
                "Someone in a gorilla costume is playing a set of drums.", "A cheetah is running behind its prey.");
    my @h = $enc->search("A gorilla plays the drums", \@docs, top_k => 2);
    is(scalar @h, 2, 'search: top_k resultados');
    is($h[0][0], 3, 'search: el primero es el del disfraz de gorila');
    ok($h[0][1] >= $h[1][1], 'search: de mayor a menor coseno');
    my $E = $enc->encode(\@docs);
    my @h2 = $enc->search("A gorilla plays the drums", $E, top_k => 2);
    is_deeply([ map { $_->[0] } @h2 ], [ map { $_->[0] } @h ], 'search con los embeddings ya calculados: lo mismo');
}

done_testing;
