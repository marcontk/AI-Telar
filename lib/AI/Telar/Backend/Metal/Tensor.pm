package AI::Telar::Backend::Metal::Tensor;
# Nombre antiguo del tensor (B3, 2026-11-27). El código vive en AI::Telar::Backend::Native::Tensor,
# común a los backends nativos. Esta clase hereda de él, así que AI::Telar::Backend::Metal::Tensor->from_...
# sigue funcionando (devuelve tensores AI::Telar::Backend::Native::Tensor), y las funciones que se llaman con
# nombre completo (AI::Telar::Backend::Metal::Tensor::_idx_packed(...), etc.) son alias de las de Native.
use strict;
use warnings;
require AI::Telar::Backend::Native::Tensor;
our @ISA = ('AI::Telar::Backend::Native::Tensor');
our $VERSION = '0.01';

{
    no strict 'refs';
    for my $n (keys %AI::Telar::Backend::Native::Tensor::) {
        next unless defined &{"AI::Telar::Backend::Native::Tensor::$n"};
        next if defined &{"AI::Telar::Backend::Metal::Tensor::$n"};
        *{"AI::Telar::Backend::Metal::Tensor::$n"} = \&{"AI::Telar::Backend::Native::Tensor::$n"};
    }
    # subclase interna (slices)
    @{"AI::Telar::Backend::Metal::Tensor::View::ISA"} = ('AI::Telar::Backend::Native::Tensor::View');
}

1;

__END__

=encoding UTF-8

=head1 NAME

AI::Telar::Backend::Metal::Tensor - old name of L<AI::Telar::Backend::Native::Tensor>

=head1 DESCRIPTION

Kept for compatibility. New code uses L<AI::Telar::Tensor> (constructors of the active backend) and checks
C<< $t->isa('AI::Telar::Tensor') >>.

=cut
