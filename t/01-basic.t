#!/usr/bin/env perl
use strict;
use warnings;
use Test::More;
use Test::Exception;  # para lives_ok oficial


use_ok('AI::Telar');
use_ok('AI::Telar::Tensor');

# Test 1: disponibilidad
my $available = AI::Telar::Backend::XS::is_available();
ok($available, 'el backend activo está disponible');

SKIP: {
  skip 'backend no disponible', 1 unless $available;

  # Init
  lives_ok { AI::Telar::Backend::XS::initialize() } 'initialize() should succeed';

  # Listar dispositivos
  my $devices_list = AI::Telar::Backend::XS::list_devices();
  ok(ref($devices_list) eq 'ARRAY', 'list_devices returns ARRAY ref');
  ok(@$devices_list > 0, 'al menos un dispositivo');

  # Info dispositivo
  my $device_info = $devices_list->[0];
  ok(exists $device_info->{name},   'Device has name');
  ok(exists $device_info->{memory}, 'Device has memory');
  ok($device_info->{memory} > 0,    'Device memory > 0');

  # Device object
  my $context;
  lives_ok { $context = AI::Telar->context } 'AI::Telar->context';
  isa_ok($context, 'AI::Telar::Context');
  my $device = $context->get_device;
  my $def = AI::Telar::Backend::module()->can('default_device_id');   # Metal: la primera GPU headless (Mac Pro: 1)
  is($device->get_id(), ($def ? $def->() : 0), 'el contexto usa el dispositivo por omisión del backend');
  ok(length($device->get_name()) > 0, 'Device name non-empty');
  ok($device->get_memory_size() > 0,  'Device memory size > 0');

  # Context

  # Tensor 1D
  my $simple_data = [1.0,2.0,3.0,4.0,5.0];
  my $tensor;
  lives_ok { $tensor = AI::Telar::Tensor->from_array($simple_data, $context) }
           'Tensor->from_array 1D';
  isa_ok($tensor, 'AI::Telar::Tensor');
  is_deeply($tensor->to_array(), $simple_data, '1D round-trip');

  # Tensor 2D
  my $matrix_data = [[1.0,2.0,3.0],[4.0,5.0,6.0]];
  my $matrix_tensor;
  lives_ok { $matrix_tensor = AI::Telar::Tensor->from_array($matrix_data, $context) }
           'Tensor->from_array 2D';
  is_deeply($matrix_tensor->to_array(), $matrix_data, '2D round-trip');

  # Element-wise add
  my $data_a = [1.0,2.0,3.0,4.0];
  my $data_b = [2.0,3.0,4.0,5.0];
  my $expected_sum = [3.0,5.0,7.0,9.0];
  my $tensor_a = AI::Telar::Tensor->from_array($data_a, $context);
  my $tensor_b = AI::Telar::Tensor->from_array($data_b, $context);
  my $sum_result;
  lives_ok { $sum_result = $tensor_a->add($tensor_b) } 'add()';
  is_deeply($sum_result->to_array(), $expected_sum, 'add() correct');

  # Matmul
  my $mat_a = [[1.0,2.0],[3.0,4.0]];
  my $mat_b = [[5.0,6.0],[7.0,8.0]];
  my $expected_matmul = [[19.0,22.0],[43.0,50.0]];
  my $tensor_mat_a = AI::Telar::Tensor->from_array($mat_a, $context);
  my $tensor_mat_b = AI::Telar::Tensor->from_array($mat_b, $context);
  my $matmul_result;
  lives_ok { $matmul_result = $tensor_mat_a->matmul($tensor_mat_b) } 'matmul()';
  is_deeply($matmul_result->to_array(), $expected_matmul, 'matmul() correct');

  # ReLU
  my $activation_data = [-2.0,-1.0,0.0,1.0,2.0];
  my $activation_tensor = AI::Telar::Tensor->from_array($activation_data, $context);
  my $relu_result;
  lives_ok { $relu_result = $activation_tensor->relu() } 'relu()';
  is_deeply($relu_result->to_array(), [0.0,0.0,0.0,1.0,2.0], 'relu() correct');

  # Finalize
  lives_ok { AI::Telar::Backend::XS::finalize() } 'finalize()';
}

done_testing();
