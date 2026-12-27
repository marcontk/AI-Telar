package AI::Telar::Text::SentenceEncoder;
# Embeddings de frases con un modelo de sentence-transformers exportado a ONNX (2026-12-08), sin Python:
#   my $enc = AI::Telar::Text::SentenceEncoder->new;                          # all-MiniLM-L6-v2 (se baja la primera vez)
#   my $enc = AI::Telar::Text::SentenceEncoder->new('data/minilm');          # o una carpeta con model.onnx + vocab.txt
#   my $E   = $enc->encode([ "The weather is lovely today.", "It's so sunny outside!" ]);   # PDL (N, 384), norma 1
#   my $S   = $enc->similarity($E, $E);                                       # PDL (N, N) de cosenos
# Tokeniza con WordPiece, arma lotes de batch_size frases rellenadas con [PAD] y la máscara de atención, ejecuta el
# transformer importado en Telar (GPU) y promedia los vectores de los tokens (sin el relleno), normalizados como
# sentence-transformers (mean pooling + normalize). La red se construye por largo de lote, redondeado hacia arriba a
# múltiplos de 16, y se guarda para reutilizarla.
use strict;
use warnings;
use PDL::Lite;
use AI::Telar;
use AI::Telar::Import::ONNX;
use AI::Telar::Text::WordPiece;
use File::Path ();
use File::Spec;
use Digest::SHA ();

our $DEFAULT_MODEL = 'sentence-transformers/all-MiniLM-L6-v2';
our $HF_BASE       = 'https://huggingface.co';

# Modelos conocidos: una revisión fija del repositorio de Hugging Face (no 'main', que puede cambiar) y el SHA-256 de cada
# archivo. Lo que se baja se compara con estos hashes antes de entrar a la caché, y lo que ya está en la caché se
# comprueba al cargarlo. Revisión y hashes verificados el 2026-12-27.
our %KNOWN = (
    'sentence-transformers/all-MiniLM-L6-v2' => {
        revision => '1110a243fdf4706b3f48f1d95db1a4f5529b4d41',
        sha256   => { 'model.onnx' => '6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452',
                      'vocab.txt'  => '07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3' },
    },
);

# Carpeta de la caché de modelos: $TELAR_HOME/models, o ~/.cache/telar/models ($XDG_CACHE_HOME si está definida)
sub cache_dir {
    my $base = $ENV{TELAR_HOME} ? File::Spec->catdir($ENV{TELAR_HOME}, 'models')
             : File::Spec->catdir($ENV{XDG_CACHE_HOME} // File::Spec->catdir($ENV{HOME} // '.', '.cache'), 'telar', 'models');
    return $base;
}

# Nombre de un modelo de Hugging Face ('all-MiniLM-L6-v2' o 'org/nombre') -> (repo, carpeta en la caché)
sub _resolve {
    my ($name) = @_;
    my $repo = $name =~ m{/} ? $name : "sentence-transformers/$name";
    die "SentenceEncoder: '$name' no es una carpeta ni un nombre de modelo de Hugging Face\n"
        unless $repo =~ m{^[\w.-]+/[\w.-]+$};
    (my $d = $repo) =~ s{/}{__};
    return ($repo, File::Spec->catdir(cache_dir(), $d));
}

sub _sha256_file {
    my ($file) = @_;
    my $d = Digest::SHA->new(256);
    $d->addfile($file, 'b');
    return $d->hexdigest;
}

# Baja $url a $file (vía un temporal: un corte no deja un archivo a medias). HTTP::Tiny si tiene SSL; si no, curl o wget.
# Siempre verifica el certificado TLS del servidor (verify_SSL => 1; curl y wget lo hacen por omisión). Con $sha256,
# el archivo bajado se compara con ese hash y solo entra a la caché si coincide.
sub _download {
    my ($url, $file, $sha256) = @_;
    my $tmp = "$file.part";
    unlink $tmp;
    print STDERR "SentenceEncoder: bajando $url\n";
    require HTTP::Tiny;
    if (HTTP::Tiny->can_ssl) {
        my $r = HTTP::Tiny->new(agent => 'AI-Telar', verify_SSL => 1)->mirror($url, $tmp);
        die "SentenceEncoder: no se pudo bajar $url: $r->{status} $r->{reason}\n" unless $r->{success};
    } elsif (system('curl', '-fsSL', '--proto', '=https', '-o', $tmp, $url) == 0
             || system('wget', '-q', '--https-only', '-O', $tmp, $url) == 0) {
    } else {
        unlink $tmp;
        die "SentenceEncoder: no se pudo bajar $url (HTTP::Tiny sin SSL, y curl y wget fallaron).\n"
          . "  Instala IO::Socket::SSL, o baja el archivo a mano a $file\n";
    }
    if (defined $sha256) {
        my $got = _sha256_file($tmp);
        if (lc $got ne lc $sha256) {
            unlink $tmp;
            die "SentenceEncoder: el SHA-256 de $url no coincide (esperado $sha256, recibido $got); no se guardó.\n";
        }
    }
    rename $tmp, $file or die "SentenceEncoder: no puedo renombrar $tmp: $!\n";
}

sub new {
    my ($class, $dir, %o) = @_;
    ($dir, %o) = (undef, $dir, %o) if defined $dir && @_ % 2 == 1 && !ref $dir && $dir =~ /^(model|vocab|batch_size|max_length|normalize|round|do_lower_case|download|revision|sha256)$/;
    $dir //= $DEFAULT_MODEL;
    if (!-d $dir && !defined $o{model}) {                            # nombre de un modelo: la caché, o bajarlo
        my ($repo, $cd) = _resolve($dir);
        my $known = $KNOWN{$repo};
        my $rev   = $o{revision} // ($known ? $known->{revision} : 'main');
        die "SentenceEncoder: revision '$rev' no es válida\n" unless $rev =~ m{^[\w.-]+$};
        my %sum = ($known && $rev eq $known->{revision} ? %{ $known->{sha256} } : (), %{ $o{sha256} // {} });
        my %f = ('model.onnx' => 'onnx/model.onnx', 'vocab.txt' => 'vocab.txt');
        for my $k (sort keys %f) {
            my $file = File::Spec->catfile($cd, $k);
            if (-s $file) {                                          # ya en la caché: se comprueba si hay hash
                if (defined $sum{$k} && lc _sha256_file($file) ne lc $sum{$k}) {
                    die "SentenceEncoder: $file no coincide con el SHA-256 esperado ($sum{$k}).\n"
                      . "  Bórralo para que se baje de nuevo, o pasa una carpeta verificada a mano.\n";
                }
                next;
            }
            die "SentenceEncoder: falta $file y download => 0\n" if defined $o{download} && !$o{download};
            warn "SentenceEncoder: $repo se baja de '$rev' sin SHA-256 para comprobar $k;"
               . " para fijarlo, pasa revision => '<commit>' y sha256 => { '$k' => '...' }\n" unless defined $sum{$k};
            File::Path::make_path($cd);
            _download("$HF_BASE/$repo/resolve/$rev/$f{$k}", $file, $sum{$k});
        }
        $dir = $cd;
    }
    my $onnx = $o{model} // "$dir/model.onnx";
    my $voc  = $o{vocab} // "$dir/vocab.txt";
    die "SentenceEncoder: falta $voc (se necesita un modelo con tokenizador WordPiece de BERT y su vocab.txt)\n" unless -e $voc;
    return bless { tok => AI::Telar::Text::WordPiece->new($voc, (defined $o{do_lower_case} ? (do_lower_case => $o{do_lower_case}) : ())),
                   onnx => AI::Telar::Import::ONNX::read_onnx($onnx), batch_size => $o{batch_size} // 32,
                   max_length => $o{max_length} // 256, normalize => $o{normalize} // 1, round => $o{round} // 16,
                   nets => {} }, $class;
}
sub tokenizer { $_[0]{tok} }

sub _net {
    my ($self, $L) = @_;
    my $has_tt = grep { $_->{name} eq 'token_type_ids' } @{ $self->{onnx}{graph}{data_inputs} };
    return $self->{nets}{$L} //= AI::Telar::Import::ONNX::load_model($self->{onnx}, batch_size => $self->{batch_size},
                                    seq_length => $L, ($has_tt ? (values => { token_type_ids => 0 }) : ()));
}

sub encode {
    my ($self, $texts) = @_;
    $texts = [ $texts ] unless ref $texts;
    my $B = $self->{batch_size}; my $tok = $self->{tok};
    my @rows;
    for (my $i = 0; $i < @$texts; $i += $B) {
        my @chunk = @{$texts}[ $i .. ($i + $B - 1 < $#$texts ? $i + $B - 1 : $#$texts) ];
        my @ids = map { [ $tok->encode($_, max_length => $self->{max_length}) ] } @chunk;
        my $L = 0; for (@ids) { $L = @$_ if @$_ > $L }
        $L = $self->{round} * int(($L + $self->{round} - 1) / $self->{round}) if $self->{round};
        $L = $self->{max_length} if $L > $self->{max_length};
        my $n = @ids;
        my $X = PDL->zeroes($n, $L) + $tok->pad_id; my $M = PDL->zeroes($n, $L);
        for my $k (0 .. $n - 1) { my $m = @{ $ids[$k] }; $X->slice("($k),0:" . ($m - 1)) .= PDL->pdl($ids[$k]); $M->slice("($k),0:" . ($m - 1)) .= 1 }
        my $h = $self->_net($L)->predict($X, $M);                                    # (n, L, D)
        my $e = ($h * $M->dummy(2, 1))->mv(1, 0)->sumover / $M->xchg(0, 1)->sumover->dummy(1, 1);   # (n, D)
        $e = $e / sqrt(($e * $e)->xchg(0, 1)->sumover)->dummy(1, 1) if $self->{normalize};
        push @rows, $e;
    }
    return @rows > 1 ? $rows[0]->glue(0, @rows[1 .. $#rows]) : $rows[0];
}

# search($consulta, \@documentos o embeddings PDL (N, D), top_k => 5): los más parecidos, como lista de
# [índice, coseno] de mayor a menor. Con una lista de textos, sus embeddings se calculan (pasar el PDL para reutilizarlos).
sub search {
    my ($self, $query, $docs, %o) = @_;
    my $E = ref $docs eq 'ARRAY' ? $self->encode($docs) : $docs;
    my $q = $self->encode([ $query ]);
    my $s = $self->similarity($q, $E)->flat;                                    # coseno con cada documento
    my $n = $s->nelem; my $k = $o{top_k} // 5; $k = $n if $k > $n;
    my @i = reverse $s->qsorti->list;
    return map { [ $i[$_], $s->at($i[$_]) ] } 0 .. $k - 1;
}

sub similarity {                                    # cosenos entre las filas (con embeddings normalizados)
    my ($self, $A, $B) = @_;
    my $na = sqrt(($A * $A)->xchg(0, 1)->sumover)->dummy(1, 1);
    my $nb = sqrt(($B * $B)->xchg(0, 1)->sumover)->dummy(1, 1);
    return ($A / $na)->xchg(0, 1) x ($B / $nb);     # (Nb, Na) en dims de PDL: ->at(j, i) = coseno(A_i, B_j)
}

1;

__END__

=encoding UTF-8

=head1 NAME

AI::Telar::Text::SentenceEncoder - sentence embeddings with a sentence-transformers ONNX model, in Telar

=head1 SYNOPSIS

  use AI::Telar::Text::SentenceEncoder;

  # semantic search in Perl, no Python: all-MiniLM-L6-v2 is downloaded once (90 MB) and cached
  my $enc  = AI::Telar::Text::SentenceEncoder->new;
  my @docs = ("A man is eating food.", "A man is riding a horse.", "A monkey is playing drums.",
              "Someone in a gorilla costume is playing a set of drums.", "A cheetah is running behind its prey.");
  for my $hit ($enc->search("A gorilla plays the drums", \@docs, top_k => 2)) {
      printf "%.3f  %s\n", $hit->[1], $docs[ $hit->[0] ];
  }

  my $E = $enc->encode([ "The weather is lovely today.", "It's so sunny outside!" ]);   # PDL (N, 384)
  my $S = $enc->similarity($E, $E);                                  # $S->at(j, i) = cos(E_i, E_j)

  my $local = AI::Telar::Text::SentenceEncoder->new('data/minilm');  # or a folder with model.onnx and vocab.txt

=head1 DESCRIPTION

Tokenizes with L<AI::Telar::Text::WordPiece>, batches C<batch_size> texts (default 32) padded with C<[PAD]> plus the
attention mask, runs the transformer imported with L<AI::Telar::Import::ONNX> (C<load_model> folds the graph for the
batch length, turns C<attention_mask> into a mask input and fuses LayerNorm and GELU), and averages the token vectors
(padding excluded), L2-normalized: the mean pooling of sentence-transformers. Tested with
C<sentence-transformers/all-MiniLM-L6-v2> (C<onnx/model.onnx>): similarities match the published ones to 4 decimals.
Options: C<max_length> (256), C<round> (batch length rounded up to a multiple, 16; one network per length is kept),
C<normalize> (1), C<model>, C<vocab>, C<do_lower_case>, C<download> (1; 0 forbids downloading), C<revision> and
C<sha256> (see below).

C<new> takes a folder with C<model.onnx> and C<vocab.txt>, or the name of a Hugging Face model (C<all-MiniLM-L6-v2>,
or C<org/name>; without an argument, C<sentence-transformers/all-MiniLM-L6-v2>). A name is looked up in the cache
(C<$TELAR_HOME/models>, or C<~/.cache/telar/models>) and, the first time, C<onnx/model.onnx> and C<vocab.txt> are
downloaded from the model's repository (L<HTTP::Tiny> with SSL, or C<curl> / C<wget>). The model must have a BERT
WordPiece tokenizer (a C<vocab.txt>) and an ONNX export in C<onnx/model.onnx>, as the sentence-transformers models do.

Downloads always verify the server's TLS certificate (C<verify_SSL =E<gt> 1> in HTTP::Tiny, the default in curl and
wget). For C<sentence-transformers/all-MiniLM-L6-v2> the files come from a fixed commit of the repository, not from
C<main>, and their SHA-256 is checked before they enter the cache; files already in the cache are checked when the
model is loaded. For other models pass C<revision =E<gt> '<commit>'> and C<sha256 =E<gt> { 'model.onnx' =E<gt> '...',
'vocab.txt' =E<gt> '...' }> to get the same guarantees; without them the files come from C<main> unchecked, with a
warning. In production you can also download and verify the files yourself and pass the folder to C<new>.

C<search($query, \@texts | $embeddings, top_k =E<gt> 5)> returns the C<top_k> most similar documents as
C<[index, cosine]> pairs, best first. Pass the embeddings PDL from C<encode> to search the same documents many times.

=cut
