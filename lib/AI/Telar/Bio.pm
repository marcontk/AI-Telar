package AI::Telar::Bio;
# Secuencias biológicas (ADN, ARN, proteínas) a tensores de Telar, para usar con BioPerl o sin él (2026-12-08).
#
#   use AI::Telar::Bio qw(one_hot seq_ids from_fasta from_seqio reverse_complement);
#   my @r = from_seqio('genes.gb', format => 'genbank');        # con BioPerl: lista de Bio::Seq
#   my @r = from_fasta('genes.fa');                              # sin BioPerl: [ { id, desc, seq }, ... ]
#   my $X = one_hot(\@r, alphabet => 'dna', length => 400);      # PDL float (N, L, 4)
#   my ($I, $vocab) = seq_ids(\@r, alphabet => 'dna', k => 3);   # PDL float (N, L') de ids para Embedding
#
# Las secuencias pueden ser cadenas, hashes { seq => ... } u objetos con ->seq (Bio::Seq, Bio::PrimarySeq...).
# BioPerl no es requisito: solo from_seqio lo carga, al llamarla.
use strict;
use warnings;
use Carp;
use Scalar::Util ();
use Exporter 'import';
use PDL::Lite;
our @EXPORT_OK = qw(one_hot seq_ids index_codes from_fasta from_seqio reverse_complement alphabet);

my %ALPHA = (dna => 'ACGT', rna => 'ACGU', protein => 'ACDEFGHIKLMNPQRSTVWY');   # proteína: los 20 estándar
sub alphabet { my $a = lc(shift // 'dna'); $ALPHA{$a} // croak "AI::Telar::Bio: alfabeto '$a' (dna | rna | protein)" }

# texto de una secuencia: cadena, { seq => ... } u objeto con ->seq
sub _str {
    my ($s) = @_;
    return '' unless defined $s;
    return $s->seq // '' if Scalar::Util::blessed($s) && $s->can('seq');
    return $s->{seq} // '' if ref $s eq 'HASH';
    croak "AI::Telar::Bio: no sé leer una secuencia de tipo " . ref($s) if ref $s;
    return $s;
}
my %CODER;                                          # alfabeto -> sub que pasa letras a códigos 0..A-1 (255 = otra)
sub _coder {
    my ($name) = @_;
    return $CODER{$name} //= do {
        my $al = alphabet($name);
        my @from = split //, $al . lc $al;
        my @to   = (0 .. length($al) - 1) x 2;
        if ($name eq 'dna') { push @from, 'U', 'u'; push @to, 3, 3 }           # U se lee como T en ADN
        if ($name eq 'rna') { push @from, 'T', 't'; push @to, 3, 3 }           # y T como U en ARN
        my $from = join '', @from;
        my $to   = join '', map { sprintf '\\x%02x', $_ } @to;
        my $top  = sprintf '\\x%02x', length($al) - 1;
        # tr: letras -> códigos; luego todo lo que no sea un código válido -> 255
        my $code = "sub { my \$s = shift; \$s =~ tr/$from/$to/; \$s =~ tr/\\x00-$top/\\xff/c; \$s }";
        eval $code or croak "AI::Telar::Bio: no pude armar el codificador de '$name': $@";
    };
}

# índices (L, N) byte: 0..A-1 por letra, 255 para letras ambiguas (N, X, -), huecos y relleno
sub _index {
    my ($seqs, %o) = @_;
    my $name = lc($o{alphabet} // 'dna');
    my $enc  = _coder($name);
    my @c    = map { $enc->(_str($_)) } @$seqs;
    my $L    = $o{length} // do { my $m = 0; for (@c) { $m = length if length > $m } $m };
    croak "AI::Telar::Bio: length debe ser > 0" unless $L > 0;
    my $trim = $o{trim} // 'end';
    croak "AI::Telar::Bio: trim 'end' | 'start' | 'center'" unless $trim =~ /^(end|start|center)$/;
    my $buf = '';
    for my $s (@c) {
        if (length($s) > $L) {
            $s = $trim eq 'end' ? substr($s, 0, $L) : $trim eq 'start' ? substr($s, -$L) : substr($s, int((length($s) - $L) / 2), $L);
        }
        $buf .= $s . ("\xff" x ($L - length $s));                              # relleno al final
    }
    my $p = PDL->zeroes(PDL::byte(), $L, scalar @c);
    ${ $p->get_dataref } = $buf; $p->upd_data;
    return ($p, $L, length alphabet($name));
}

# index_codes(\@seqs, alphabet => 'dna', length => L, trim => 'end'): PDL byte (N, L) con el índice de cada letra en el
# alfabeto (ADN: A 0, C 1, G 2, T 3) y 255 para letras ambiguas y relleno; compacto para guardar en disco.
sub index_codes { my ($seqs, %o) = @_; croak "index_codes: se espera una lista de secuencias" unless ref $seqs eq 'ARRAY' && @$seqs;
    my ($I) = _index($seqs, %o); return $I->xchg(0, 1)->sever }

# one_hot(\@seqs, alphabet => 'dna', length => L, trim => 'end'): PDL float (N, L, A). Letras ambiguas y relleno: 0.
sub one_hot {
    my ($seqs, %o) = @_;
    croak "one_hot: se espera una lista de secuencias" unless ref $seqs eq 'ARRAY' && @$seqs;
    my ($I, $L, $A) = _index($seqs, %o);
    my $t = $I->xchg(0, 1);                                                    # (N, L)
    my $oh = PDL->zeroes(PDL::float(), scalar @$seqs, $L, $A);
    $oh->slice(":,:,($_)") .= ($t == $_) for 0 .. $A - 1;
    return $oh;
}

# seq_ids(\@seqs, alphabet => 'dna', k => 1, stride => 1, length => L): ids para una capa Embedding.
# 0 = relleno, 1 = desconocido (k-mero con una letra ambigua), 2.. = k-meros en orden lexicográfico del alfabeto.
# En lista devuelve también el vocabulario { k-mero => id } (input_dim de Embedding = número de ids).
sub seq_ids {
    my ($seqs, %o) = @_;
    croak "seq_ids: se espera una lista de secuencias" unless ref $seqs eq 'ARRAY' && @$seqs;
    my $k = $o{k} // 1; my $st = $o{stride} // 1;
    croak "seq_ids: k y stride deben ser >= 1" unless $k >= 1 && $st >= 1;
    my ($I, $L, $A) = _index($seqs, %o, length => undef);                     # sin recortar todavía
    my $n = @$seqs;
    my @rows; my $W = 0;
    for my $r (0 .. $n - 1) {
        my @c = $I->slice(":,($r)")->list;
        my $len = length _coder(lc($o{alphabet} // 'dna'))->(_str($seqs->[$r]));
        my @ids;
        for (my $i = 0; $i + $k <= $len; $i += $st) {
            my $id = 0; my $bad = 0;
            for my $j (0 .. $k - 1) { my $v = $c[ $i + $j ]; if ($v == 255) { $bad = 1; last } $id = $id * $A + $v }
            push @ids, $bad ? 1 : $id + 2;
        }
        push @rows, \@ids; $W = @ids if @ids > $W;
    }
    my $Lo = $o{length} // $W;
    my $X = PDL->zeroes(PDL::float(), $n, $Lo);
    for my $r (0 .. $n - 1) {
        my @ids = @{ $rows[$r] }; splice @ids, $Lo if @ids > $Lo;
        $X->slice("($r),0:" . ($#ids)) .= PDL->pdl(\@ids) if @ids;
    }
    return $X unless wantarray;
    my $al = alphabet($o{alphabet} // 'dna');
    my %voc = ('<pad>' => 0, '<unk>' => 1);
    my @L = split //, $al;
    my @km = ('');
    @km = map { my $p = $_; map { $p . $_ } @L } @km for 1 .. $k;
    $voc{ $km[$_] } = $_ + 2 for 0 .. $#km;
    return ($X, \%voc);
}

# complemento reverso de ADN (o ARN con rna => 1); conserva mayúsculas y minúsculas y deja igual lo ambiguo
sub reverse_complement {
    my ($s, %o) = @_;
    my $t = reverse _str($s);
    if ($o{rna}) { $t =~ tr/ACGUacgu/UGCAugca/ } else { $t =~ tr/ACGTacgtRYKMBVDHrykmbvdh/TGCAtgcaYRMKVBHDyrmkvbhd/ }
    return $t;
}

# from_fasta($archivo): FASTA en Perl puro (también .gz) -> [ { id, desc, seq }, ... ]; no necesita BioPerl
sub from_fasta {
    my ($file) = @_;
    my $fh;
    if ($file =~ /\.gz$/) { require IO::Uncompress::Gunzip; $fh = IO::Uncompress::Gunzip->new($file) or croak "from_fasta: $file: $IO::Uncompress::Gunzip::GunzipError" }
    else { open $fh, '<', $file or croak "from_fasta: no puedo abrir $file: $!" }
    my (@r, $cur);
    while (my $l = <$fh>) {
        $l =~ s/\r?\n\z//;
        if ($l =~ /^>(\S*)\s*(.*)/) { push @r, $cur = { id => $1, desc => $2, seq => '' } }
        elsif (defined $cur) { $l =~ s/\s+//g; $cur->{seq} .= $l }
    }
    return @r;
}

# from_seqio($archivo, format => 'fasta'): con BioPerl (Bio::SeqIO, cualquier formato que lea) -> lista de objetos
# Bio::Seq. Si BioPerl no está instalado, muere con un mensaje claro (el resto del módulo no lo necesita).
sub from_seqio {
    my ($file, %o) = @_;
    unless (eval { require Bio::SeqIO; 1 }) {
        croak "from_seqio necesita BioPerl (Bio::SeqIO), que no está instalado: cpanm BioPerl. "
            . "Para FASTA sin BioPerl: from_fasta";
    }
    my $in = Bio::SeqIO->new(-file => $file, (defined $o{format} ? (-format => $o{format}) : ()));
    my @r; while (my $s = $in->next_seq) { push @r, $s }
    return @r;
}

1;

__END__

=encoding UTF-8

=head1 NAME

AI::Telar::Bio - biological sequences (DNA, RNA, protein) as Telar tensors, with or without BioPerl

=head1 SYNOPSIS

  use AI::Telar::Bio qw(one_hot seq_ids from_fasta from_seqio reverse_complement);

  my @seqs = from_seqio('genes.gb', format => 'genbank');      # BioPerl: Bio::Seq objects
  my @seqs = from_fasta('genes.fa.gz');                         # no BioPerl: [ { id, desc, seq }, ... ]

  my $X = one_hot(\@seqs, alphabet => 'dna', length => 400);    # PDL float (N, L, 4) for Conv1D / LSTM
  my ($I, $vocab) = seq_ids(\@seqs, alphabet => 'protein', k => 1);   # ids (N, L) for Embedding

=head1 DESCRIPTION

Sequences may be plain strings, hashes C<< { seq => ... } >> or any object with a C<seq> method (C<Bio::Seq>,
C<Bio::PrimarySeq>, ...). BioPerl is optional: only C<from_seqio> loads it, when called, and dies with a clear
message if it is missing.

=over

=item one_hot(\@seqs, alphabet => 'dna' | 'rna' | 'protein', length => L, trim => 'end' | 'start' | 'center')

PDL float C<(N, L, A)> (A = 4, 4 or 20), the layout of a Peras sequence input. Case-insensitive; ambiguous letters
(N, X, gaps...) and padding are all-zero vectors. C<length> defaults to the longest sequence; longer ones are cut
(keeping the start, the end or the center). In DNA, U reads as T; in RNA, T as U.

=item seq_ids(\@seqs, alphabet => ..., k => 1, stride => 1, length => L)

Token ids C<(N, L)> for an C<Embedding> layer: 0 padding, 1 unknown (a k-mer with an ambiguous letter), 2.. the
k-mers in lexicographic order of the alphabet (C<input_dim> = A**k + 2). In list context also returns the
vocabulary C<< { kmer => id } >>.

=item index_codes(\@seqs, alphabet => ..., length => L, trim => ...)

PDL byte C<(N, L)> with each letter's index in the alphabet (DNA: A 0, C 1, G 2, T 3) and 255 for ambiguous letters
and padding: a compact form to store on disk.

=item reverse_complement($seq, rna => 0)

Reverse complement (IUPAC codes included), keeping case; for data augmentation.

=item from_fasta($file)

Pure-Perl FASTA reader (C<.gz> too): C<< ({ id, desc, seq }, ...) >>.

=item from_seqio($file, format => ...)

Reads any format C<Bio::SeqIO> supports and returns C<Bio::Seq> objects; requires BioPerl.

=back

=cut
