package AI::Telar::OpRegistry;
use strict; use warnings;

my %REG;   # name => { fwd=>CODE, bwd=>CODE, arity=>INT }

sub register_op {
    my ($class, %spec) = @_;
    my $name = $spec{name} or die "register_op: name requerido";
    die "op '$name' ya registrada" if $REG{$name};
    $REG{$name} = {
        fwd   => $spec{forward}   || die "forward CODE requerido",
        bwd   => $spec{backward}, # opcional por ahora
        arity => $spec{arity} // -1, # -1 = variable
    };
    return 1;
}

sub get {
    my ($class, $name) = @_;
    my $op = $REG{$name} or die "op '$name' no registrada";
    return $op;
}

1;
