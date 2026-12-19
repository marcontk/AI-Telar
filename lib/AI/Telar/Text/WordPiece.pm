package AI::Telar::Text::WordPiece;
# Tokenizador WordPiece de BERT (BertTokenizer, do_lower_case) en Perl puro, con el vocab.txt del modelo (2026-12-08).
#   my $tok = AI::Telar::Text::WordPiece->new('data/minilm/vocab.txt');
#   my @ids = $tok->encode("The weather is lovely today.", max_length => 256);   # [CLS] ... [SEP]
# Como BasicTokenizer + WordpieceTokenizer de Hugging Face: limpia caracteres de control, separa los ideogramas CJK,
# pasa a minúsculas y quita los acentos (NFD sin marcas), separa la puntuación (Unicode P y los símbolos ASCII que
# BERT trata como puntuación), y cada palabra se divide en piezas por coincidencia más larga primero ("##" para las
# piezas que siguen). Una palabra sin descomposición, o de más de 100 caracteres, es [UNK].
use strict;
use warnings;
use utf8;
use Unicode::Normalize qw(NFD);

sub new {
    my ($class, $file, %o) = @_;
    open my $fh, '<:encoding(UTF-8)', $file or die "WordPiece: no puedo abrir $file: $!\n";
    my (%v, @inv); my $i = 0;
    while (my $w = <$fh>) { $w =~ s/\r?\n\z//; $v{$w} //= $i; $inv[$i++] = $w }
    close $fh;
    my $self = bless { vocab => \%v, inv => \@inv, lower => $o{do_lower_case} // 1, max_chars => 100 }, $class;
    for my $t (qw(UNK CLS SEP PAD)) { die "WordPiece: $file no tiene [$t]\n" unless exists $v{"[$t]"} }
    @{$self}{qw(unk cls sep pad)} = @v{qw([UNK] [CLS] [SEP] [PAD])};
    return $self;
}
sub vocab_size { scalar @{ $_[0]{inv} } }
sub pad_id { $_[0]{pad} }

sub _is_punct {                                   # como _is_punctuation de BERT
    my ($c) = @_; my $o = ord $c;
    return 1 if ($o >= 33 && $o <= 47) || ($o >= 58 && $o <= 64) || ($o >= 91 && $o <= 96) || ($o >= 123 && $o <= 126);
    return $c =~ /\p{P}/ ? 1 : 0;
}
sub _is_cjk { my $o = ord $_[0];
    ($o >= 0x4E00 && $o <= 0x9FFF) || ($o >= 0x3400 && $o <= 0x4DBF) || ($o >= 0x20000 && $o <= 0x2A6DF) || ($o >= 0x2A700 && $o <= 0x2B73F)
 || ($o >= 0x2B740 && $o <= 0x2B81F) || ($o >= 0x2B820 && $o <= 0x2CEAF) || ($o >= 0xF900 && $o <= 0xFAFF) || ($o >= 0x2F800 && $o <= 0x2FA1F) }

# palabras básicas (antes de WordPiece)
sub basic_tokens {
    my ($self, $text) = @_;
    $text = '' unless defined $text;
    $text = join '', map { my $o = ord; ($o == 0 || $o == 0xFFFD || (/\p{Cc}|\p{Cf}/ && !/[\t\n\r]/)) ? '' : /\s/ ? ' ' : _is_cjk($_) ? " $_ " : $_ }
            split //, $text;
    my @out;
    for my $w (split ' ', $text) {
        if ($self->{lower}) { $w = lc $w; $w = NFD($w); $w =~ s/\p{Mn}//g }
        my $cur = '';
        for my $c (split //, $w) {
            if (_is_punct($c)) { push @out, $cur if length $cur; push @out, $c; $cur = '' }
            else { $cur .= $c }
        }
        push @out, $cur if length $cur;
    }
    return @out;
}

# piezas WordPiece de todo el texto (cadenas)
sub tokenize {
    my ($self, $text) = @_;
    my $v = $self->{vocab};
    my @t;
    for my $w ($self->basic_tokens($text)) {
        my @ch = split //, $w;
        if (@ch > $self->{max_chars}) { push @t, '[UNK]'; next }
        my ($s, @sub) = (0);
        while ($s < @ch) {
            my ($e, $found) = (scalar @ch);
            while ($e > $s) {
                my $p = join '', @ch[ $s .. $e - 1 ]; $p = "##$p" if $s > 0;
                if (exists $v->{$p}) { $found = $p; last }
                $e--;
            }
            unless (defined $found) { @sub = ('[UNK]'); last }
            push @sub, $found; $s = $e;
        }
        push @t, @sub;
    }
    return @t;
}

# ids con [CLS] y [SEP]; max_length cuenta los dos especiales (como truncation=True)
sub encode {
    my ($self, $text, %o) = @_;
    my @ids = map { $self->{vocab}{$_} // $self->{unk} } $self->tokenize($text);
    my $max = $o{max_length} // 512;
    splice @ids, $max - 2 if @ids > $max - 2;
    return ($self->{cls}, @ids, $self->{sep});
}
sub decode { my ($self, @ids) = @_; join ' ', map { $self->{inv}[$_] // '[UNK]' } @ids }

1;

__END__

=encoding UTF-8

=head1 NAME

AI::Telar::Text::WordPiece - BERT WordPiece tokenizer (lower case) in pure Perl

=head1 SYNOPSIS

  my $tok = AI::Telar::Text::WordPiece->new('data/minilm/vocab.txt');
  my @ids = $tok->encode("The weather is lovely today.", max_length => 256);   # [CLS] ... [SEP]
  my @pieces = $tok->tokenize("unaffable");                                       # un ##aff ##able

=head1 DESCRIPTION

Follows Hugging Face's BasicTokenizer + WordpieceTokenizer: removes control characters, splits CJK ideographs,
lower-cases and strips accents (NFD without combining marks), splits punctuation (Unicode P and the ASCII
symbols BERT treats as punctuation), then greedy longest-match-first word pieces (C<##> for continuations); a word
that cannot be split, or longer than 100 characters, becomes C<[UNK]>. C<encode> adds C<[CLS]> and C<[SEP]> and
truncates to C<max_length> (default 512, both special tokens included). C<< do_lower_case => 0 >> keeps case and
accents (cased models).

=cut
