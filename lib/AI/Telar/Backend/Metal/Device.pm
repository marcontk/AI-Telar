package AI::Telar::Backend::Metal::Device;

use 5.020;
use strict;
use warnings;
use Carp;

our $VERSION = '0.01';

=head1 NAME

AI::Telar::Backend::Metal::Device - Metal GPU Device Management

=head1 SYNOPSIS

    use AI::Telar::Backend::Metal::Device;
    
    # Crear dispositivo por defecto
    my $device = AI::Telar::Backend::Metal::Device->new();
    
    # Crear dispositivo específico
    my $device = AI::Telar::Backend::Metal::Device->new(device_id => 1);
    
    # Obtener información del dispositivo
    my $info = $device->get_info();
    print "Device: " . $info->{name} . "\n";
    print "Memory: " . $info->{memory} . " bytes\n";
    
    # Verificar capacidades
    print "Supports unified memory: " . $device->supports_unified_memory() . "\n";

=head1 DESCRIPTION

Este módulo encapsula la gestión de dispositivos Metal GPU para Telar.

=cut

sub new {
    my ($class, %args) = @_;
    
    my $device_id = $args{device_id} // 0;
    
    my $self = {
        device_id => $device_id,
        device_info => undef,
        _native_handle => undef,
    };
    
    bless $self, $class;
    
    $self->_initialize();
    
    return $self;
}

sub _initialize {
    my ($self) = @_;
    
    # Verificar que Metal esté disponible
    unless (AI::Telar::Backend::XS::is_available()) {
        croak "Metal GPU acceleration is not available";
    }
    
    # Obtener lista de dispositivos
    my $devices = AI::Telar::Backend::XS::list_devices();
    
    unless ($self->{device_id} < @$devices) {
        croak "Device ID " . $self->{device_id} . " not found";
    }
    
    # Almacenar información del dispositivo
    $self->{device_info} = $devices->[$self->{device_id}];
    
    return $self;
}

=head1 METHODS

=head2 get_id()

Retorna el ID del dispositivo.

=cut

sub get_id {
    my ($self) = @_;
    return $self->{device_id};
}

=head2 get_info()

Retorna un hash reference con información del dispositivo.

=cut

sub get_info {
    my ($self) = @_;
    return { %{$self->{device_info}} };  # Copia para evitar modificaciones
}

=head2 get_name()

Retorna el nombre del dispositivo.

=cut

sub get_name {
    my ($self) = @_;
    return $self->{device_info}->{name};
}

=head2 get_memory_size()

Retorna el tamaño de memoria del dispositivo en bytes.

=cut

sub get_memory_size {
    my ($self) = @_;
    return $self->{device_info}->{memory};
}

=head2 is_discrete()

Retorna true si el dispositivo es una GPU discreta.

=cut

sub is_discrete {
    my ($self) = @_;
    return $self->{device_info}->{is_discrete};
}

=head2 supports_unified_memory()

Retorna true si el dispositivo soporta memoria unificada.

=cut

sub supports_unified_memory {
    my ($self) = @_;
    # En macOS, generalmente soportan memoria unificada
    return !$self->is_discrete();
}

=head2 get_max_threads_per_group()

Retorna el número máximo de threads por grupo de trabajo.

=cut

sub get_max_threads_per_group {
    my ($self) = @_;
    return $self->{device_info}->{max_threads_per_group} // 1024;
}

=head2 get_max_buffer_length()

Retorna el tamaño máximo de buffer soportado.

=cut

sub get_max_buffer_length {
    my ($self) = @_;
    return $self->{device_info}->{max_buffer_length} // (1 << 30); # 1GB default
}

=head2 estimate_performance()

Estima el rendimiento relativo del dispositivo (0.0 - 1.0).

=cut

sub estimate_performance {
    my ($self) = @_;
    
    my $base_score = 0.5;
    
    # Bonificación por memoria
    my $memory_gb = $self->get_memory_size() / (1024**3);
    $base_score += min(0.3, $memory_gb / 32.0 * 0.3);
    
    # Bonificación por GPU discreta
    $base_score += 0.2 if $self->is_discrete();
    
    # Penalización si es muy antigua (heurística basada en nombre)
    my $name = $self->get_name();
    if ($name =~ /Intel.*HD|Intel.*Iris.*Pro.*5/i) {
        $base_score -= 0.2;
    }
    
    return min(1.0, max(0.1, $base_score));
}

=head2 is_suitable_for_training()

Retorna true si el dispositivo es adecuado para entrenamiento.

=cut

sub is_suitable_for_training {
    my ($self) = @_;
    
    # Criterios para entrenamiento:
    # - Al menos 4GB de memoria
    # - Rendimiento estimado > 0.4
    
    return ($self->get_memory_size() >= 4 * 1024**3) && 
           ($self->estimate_performance() > 0.4);
}

=head2 is_suitable_for_inference()

Retorna true si el dispositivo es adecuado para inferencia.

=cut

sub is_suitable_for_inference {
    my ($self) = @_;
    
    # Criterios más relajados para inferencia:
    # - Al menos 2GB de memoria
    # - Rendimiento estimado > 0.2
    
    return ($self->get_memory_size() >= 2 * 1024**3) && 
           ($self->estimate_performance() > 0.2);
}

=head2 benchmark()

Ejecuta un benchmark básico del dispositivo.

Returns: Hash con resultados del benchmark.

=cut

sub benchmark {
    my ($self) = @_;
    
    eval {
        require AI::Telar::Backend::Metal::Context;
        require AI::Telar::Backend::Metal::Tensor;
    };
    
    if ($@) {
        carp "Cannot run benchmark: required modules not available";
        return {};
    }
    
    my $context = AI::Telar::Backend::Metal::Context->new($self);
    my $results = {};
    
    # Benchmark de multiplicación de matrices
    eval {
        my $size = 512;  # Matriz 512x512
        
        my $matrix_a = [];
        my $matrix_b = [];
        
        # Llenar matrices con datos aleatorios
        for my $i (0..$size-1) {
            $matrix_a->[$i] = [];
            $matrix_b->[$i] = [];
            for my $j (0..$size-1) {
                $matrix_a->[$i][$j] = rand();
                $matrix_b->[$i][$j] = rand();
            }
        }
        
        my $tensor_a = AI::Telar::Backend::Metal::Tensor->from_array($matrix_a, $context);
        my $tensor_b = AI::Telar::Backend::Metal::Tensor->from_array($matrix_b, $context);
        
        my $start_time = time();
        
        # Realizar 10 multiplicaciones
        for my $iter (1..10) {
            my $result = $tensor_a->matmul($tensor_b);
        }
        
        my $elapsed = time() - $start_time;
        
        # GFLOPS aproximados (2 * N^3 * iterations / time)
        my $gflops = (2.0 * $size**3 * 10) / ($elapsed * 1e9);
        
        $results->{matmul_gflops} = sprintf("%.2f", $gflops);
        $results->{matmul_time_seconds} = sprintf("%.3f", $elapsed);
    };
    
    if ($@) {
        $results->{matmul_error} = "$@";
    }
    
    # Benchmark de operaciones elementales
    eval {
        my $size = 1_000_000;  # 1M elementos
        
        my @data_a = map { rand() } 1..$size;
        my @data_b = map { rand() } 1..$size;
        
        my $tensor_a = AI::Telar::Backend::Metal::Tensor->from_array(\@data_a, $context);
        my $tensor_b = AI::Telar::Backend::Metal::Tensor->from_array(\@data_b, $context);
        
        my $start_time = time();
        
        # Realizar 100 sumas
        for my $iter (1..100) {
            my $result = $tensor_a->add($tensor_b);
        }
        
        my $elapsed = time() - $start_time;
        
        # Elementos por segundo
        my $elements_per_sec = ($size * 100) / $elapsed;
        
        $results->{elementwise_elements_per_sec} = sprintf("%.0f", $elements_per_sec);
        $results->{elementwise_time_seconds} = sprintf("%.3f", $elapsed);
    };
    
    if ($@) {
        $results->{elementwise_error} = "$@";
    }
    
    return $results;
}

=head2 to_string()

Retorna representación en string del dispositivo.

=cut

sub to_string {
    my ($self) = @_;
    
    my $info = $self->get_info();
    my $memory_gb = sprintf("%.1f", $info->{memory} / (1024**3));
    
    return sprintf(
        "MetalDevice[%d]: %s (%s GB, %s)",
        $self->get_id(),
        $info->{name},
        $memory_gb,
        $self->is_discrete() ? "Discrete" : "Integrated"
    );
}

# Cleanup automático
sub DESTROY {
    my ($self) = @_;
    
    # Cleanup si es necesario
    if ($self->{_native_handle}) {
        # Llamar función de cleanup nativa si existe
    }
}

=head1 CLASS METHODS

=head2 list_all()

Lista todos los dispositivos Metal disponibles.

Returns: Array reference de objetos Device.

=cut

sub list_all {
    my ($class) = @_;
    
    my $devices_info = AI::Telar::Backend::XS::list_devices();
    my @devices;
    
    for my $i (0..$#{$devices_info}) {
        push @devices, $class->new(device_id => $i);
    }
    
    return \@devices;
}

=head2 get_default()

Retorna el dispositivo Metal por defecto.

=cut

sub get_default {
    my ($class) = @_;
    return $class->new(device_id => 0);
}

=head2 get_best_for_training()

Retorna el mejor dispositivo disponible para entrenamiento.

=cut

sub get_best_for_training {
    my ($class) = @_;
    
    my $devices = $class->list_all();
    my $best_device;
    my $best_score = 0;
    
    for my $device (@$devices) {
        next unless $device->is_suitable_for_training();
        
        my $score = $device->estimate_performance();
        if ($score > $best_score) {
            $best_score = $score;
            $best_device = $device;
        }
    }
    
    return $best_device || $class->get_default();
}

=head2 get_best_for_inference()

Retorna el mejor dispositivo disponible para inferencia.

=cut

sub get_best_for_inference {
    my ($class) = @_;
    
    my $devices = $class->list_all();
    my $best_device;
    my $best_score = 0;
    
    for my $device (@$devices) {
        next unless $device->is_suitable_for_inference();
        
        my $score = $device->estimate_performance();
        if ($score > $best_score) {
            $best_score = $score;
            $best_device = $device;
        }
    }
    
    return $best_device || $class->get_default();
}

# Utility function
sub min {
    my ($a, $b) = @_;
    return $a < $b ? $a : $b;
}

sub max {
    my ($a, $b) = @_;
    return $a > $b ? $a : $b;
}

1;

__END__

=head1 EXAMPLES

=head2 Seleccionar el mejor dispositivo

    use AI::Telar::Backend::Metal::Device;
    
    # Para entrenamiento
    my $training_device = AI::Telar::Backend::Metal::Device->get_best_for_training();
    print "Training device: " . $training_device->to_string() . "\n";
    
    # Para inferencia
    my $inference_device = AI::Telar::Backend::Metal::Device->get_best_for_inference();
    print "Inference device: " . $inference_device->to_string() . "\n";

=head2 Listar todos los dispositivos

    use AI::Telar::Backend::Metal::Device;
    
    my $devices = AI::Telar::Backend::Metal::Device->list_all();
    
    for my $device (@$devices) {
        print $device->to_string() . "\n";
        print "  Suitable for training: " . ($device->is_suitable_for_training() ? "Yes" : "No") . "\n";
        print "  Performance score: " . sprintf("%.2f", $device->estimate_performance()) . "\n";
        print "\n";
    }

=head2 Ejecutar benchmark

    use AI::Telar::Backend::Metal::Device;
    
    my $device = AI::Telar::Backend::Metal::Device->get_default();
    print "Benchmarking: " . $device->to_string() . "\n";
    
    my $results = $device->benchmark();
    
    if ($results->{matmul_gflops}) {
        print "Matrix Multiplication: " . $results->{matmul_gflops} . " GFLOPS\n";
    }
    
    if ($results->{elementwise_elements_per_sec}) {
        print "Elementwise Operations: " . $results->{elementwise_elements_per_sec} . " elements/sec\n";
    }

=head1 SEE ALSO

L<AI::Telar::Backend::Metal>, L<AI::Telar::Backend::Metal::Context>

=head1 AUTHOR

Your Name <your.email@example.com>

=head1 COPYRIGHT AND LICENSE

Copyright (C) 2024 by Your Name

This library is free software; you can redistribute it and/or modify
it under the same terms as Perl itself.

=cut