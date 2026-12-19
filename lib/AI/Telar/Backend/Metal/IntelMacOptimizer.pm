package AI::Telar::Backend::Metal::IntelMacOptimizer;

use strict;
use warnings;

=head1 NAME

AI::Telar::Backend::Metal::IntelMacOptimizer - Optimizaciones para Intel Mac + AMD GPU

=head1 DESCRIPTION

Optimizaciones específicas para sistemas Intel Mac con GPUs AMD discrete.
Maneja las diferencias de arquitectura y memory hierarchy.

=cut

sub new {
    my ($class, $device) = @_;
    
    my $self = {
        device => $device,
        architecture => 'x86_64',
        gpu_vendor => $device->get_gpu_vendor(),
        optimization_profile => undef,
    };
    
    bless $self, $class;
    $self->_detect_optimization_profile();
    
    return $self;
}

sub _detect_optimization_profile {
    my ($self) = @_;
    
    my $name = $self->{device}->get_name();
    my $memory = $self->{device}->get_memory_size();
    
    # Perfiles de optimización basados en GPU AMD específica
    if ($name =~ /RX\s*6[89]\d\d|Pro\s*6\d\d\d/i) {
        # GPUs AMD modernas y potentes
        $self->{optimization_profile} = {
            name => 'amd_high_end',
            tile_size => 16,
            workgroup_size => 128,
            max_buffer_mb => 512,
            use_async_compute => 1,
            memory_coalescing => 'aggressive',
        };
    } elsif ($name =~ /RX\s*5[67]\d\d|Pro\s*5\d\d\d/i) {
        # GPUs AMD de rango medio
        $self->{optimization_profile} = {
            name => 'amd_mid_range',
            tile_size => 12,
            workgroup_size => 64,
            max_buffer_mb => 256,
            use_async_compute => 0,
            memory_coalescing => 'moderate',
        };
    } else {
        # GPUs AMD más básicas o desconocidas
        $self->{optimization_profile} = {
            name => 'amd_conservative',
            tile_size => 8,
            workgroup_size => 32,
            max_buffer_mb => 128,
            use_async_compute => 0,
            memory_coalescing => 'conservative',
        };
    }
    
    # Ajustar por memoria disponible
    my $memory_gb = $memory / (1024**3);
    if ($memory_gb < 2) {
        $self->{optimization_profile}->{max_buffer_mb} = 64;
        $self->{optimization_profile}->{tile_size} = 8;
    } elsif ($memory_gb > 8) {
        $self->{optimization_profile}->{max_buffer_mb} *= 1.5;
    }
}

sub get_optimal_kernel_config {
    my ($self, $operation_type, $tensor_shapes) = @_;
    
    my $profile = $self->{optimization_profile};
    my $config = {};
    
    if ($operation_type eq 'matmul') {
        $config = $self->_get_matmul_config($tensor_shapes);
    } elsif ($operation_type eq 'conv2d') {
        $config = $self->_get_conv2d_config($tensor_shapes);
    } elsif ($operation_type eq 'elementwise') {
        $config = $self->_get_elementwise_config($tensor_shapes);
    } else {
        # Configuración por defecto
        $config = {
            threads_per_threadgroup => $profile->{workgroup_size},
            tile_size => $profile->{tile_size},
        };
    }
    
    return $config;
}

sub _get_matmul_config {
    my ($self, $shapes) = @_;
    my $profile = $self->{optimization_profile};
    
    my ($m, $n, $k) = @{$shapes->{matmul}};
    
    # Ajustar tile size basado en tamaño de matriz
    my $tile_size = $profile->{tile_size};
    
    if ($m * $n > 1_000_000) {  # Matrices grandes
        $tile_size = min($tile_size + 4, 16);
    } elsif ($m * $n < 10_000) {  # Matrices pequeñas
        $tile_size = max($tile_size - 4, 4);
    }
    
    return {
        threads_per_threadgroup => [$tile_size, $tile_size, 1],
        tile_size => $tile_size,
        use_shared_memory => $tile_size >= 8,
        kernel_variant => $profile->{name} eq 'amd_high_end' ? 'optimized' : 'standard',
    };
}

sub _get_conv2d_config {
    my ($self, $shapes) = @_;
    my $profile = $self->{optimization_profile};
    
    my $conv_info = $shapes->{conv2d};
    my ($batch, $height, $width, $channels) = @{$conv_info->{input}};
    my ($fh, $fw, $ic, $oc) = @{$conv_info->{filter}};
    
    # Para convolución, usar configuración específica AMD
    return {
        threads_per_threadgroup => [8, 8, 1],  # 8x8 output tiles
        filter_cache_size => min(64, $fh * $fw * $ic),
        output_channels_per_thread => $oc > 64 ? 4 : 1,
        use_im2col => $fh * $fw > 9,  # Para filtros grandes
    };
}

sub _get_elementwise_config {
    my ($self, $shapes) = @_;
    my $profile = $self->{optimization_profile};
    
    my $total_elements = 1;
    for my $dim (@{$shapes->{elementwise}}) {
        $total_elements *= $dim;
    }
    
    # Vectorización para operaciones elementwise
    my $vector_width = 4;  # float4
    if ($total_elements > 1_000_000) {
        $vector_width = 8;  # Usar vectorización más agresiva
    }
    
    return {
        threads_per_threadgroup => $profile->{workgroup_size},
        vector_width => $vector_width,
        elements_per_thread => max(1, int($total_elements / (1000 * $profile->{workgroup_size}))),
    };
}

sub optimize_memory_transfer {
    my ($self, $tensor_size_bytes) = @_;
    
    my $profile = $self->{optimization_profile};
    my $max_chunk = $profile->{max_buffer_mb} * 1024 * 1024;
    
    if ($tensor_size_bytes <= $max_chunk) {
        return {
            strategy => 'single_transfer',
            chunks => 1,
            chunk_size => $tensor_size_bytes,
        };
    } else {
        my $chunks = int(($tensor_size_bytes + $max_chunk - 1) / $max_chunk);
        return {
            strategy => 'chunked_transfer',
            chunks => $chunks,
            chunk_size => $max_chunk,
            use_async => $profile->{use_async_compute},
        };
    }
}

sub get_performance_hints {
    my ($self) = @_;
    
    return {
        prefer_cpu_for_small_ops => 1,          # Ops < 1000 elements mejor en CPU
        min_gpu_worthwhile_size => 10_000,      # Mínimo para que valga la pena GPU
        memory_transfer_overhead => 0.5,        # ms overhead por transferencia
        kernel_launch_overhead => 0.1,          # ms overhead por kernel
        
        # Recomendaciones específicas
        recommendations => [
            "Usar batch processing para operaciones pequeñas",
            "Mantener tensores en GPU entre operaciones cuando sea posible",
            "Considerar precisión float16 para ahorrar memoria",
            "Usar CPU para operaciones complejas no-paralelizables",
        ],
        
        # Operaciones que funcionan mejor en esta configuración
        efficient_operations => [qw(matmul conv2d elementwise_large reduction)],
        inefficient_operations => [qw(small_elementwise complex_control_flow)],
    };
}

sub benchmark_configuration {
    my ($self) = @_;
    
    # Benchmark específico para Intel Mac + AMD
    # Retorna métricas de rendimiento esperadas
    
    my $profile = $self->{optimization_profile};
    
    return {
        estimated_matmul_gflops => {
            'amd_high_end' => 150,
            'amd_mid_range' => 80,
            'amd_conservative' => 40,
        }->{$profile->{name}},
        
        estimated_memory_bandwidth_gb_s => {
            'amd_high_end' => 200,
            'amd_mid_range' => 120,
            'amd_conservative' => 80,
        }->{$profile->{name}},
        
        thermal_throttling_threshold_minutes => 15,  # Intel Mac típico
        power_efficiency_vs_apple_silicon => 0.4,   # 40% de la eficiencia
    };
}

# Utility functions
sub min { $_[0] < $_[1] ? $_[0] : $_[1] }
sub max { $_[0] > $_[1] ? $_[0] : $_[1] }

1;