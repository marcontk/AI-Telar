use strict; use warnings;
use Test::More;
use lib "$ENV{HOME}/Dev_perl/MetalFlow/AI-Telar/lib";
use AI::Telar::Graph;
use AI::Telar::DSL;

my $G   = AI::Telar::Graph->new();
my $DSL = AI::Telar::DSL->new($G);

my $data = $G->Input(name=>'data', shape=>[1,128,128,2]);
my $x    = $DSL->Convolution($data, name=>'enc1', kernel=>[3,3], num_filter=>16, pad=>'SAME');
$x       = $DSL->Activation($x, name=>'enc1_relu', act_type=>'relu');
my $out  = $DSL->Convolution($x, name=>'out', kernel=>[3,3], num_filter=>2, pad=>'SAME');

$G->_infer_out_shapes();
my @outs = $G->get_output_node_ids();
is(scalar @outs, 1, 'hay 1 salida');
my ($id) = @outs;

my ($node) = grep { $_->{id} == $id } @{ $G->{nodes} };
is($node->{name}, 'out', 'la salida es "out"');
is_deeply($node->{out_shape}, [1,128,128,2], 'shape de salida OK');

done_testing;
