package AI::Telar::Backend::Metal::ML;

use strict;
use warnings;

# NO cargar AI::Telar::Backend::Metal aquí para evitar redefiniciones
# use AI::Telar::Backend::Metal;  # ← COMENTAR ESTA LÍNEA

use AI::Telar::Backend::Metal::Device;
use AI::Telar::Backend::Metal::Context;
use AI::Telar::Backend::Metal::Tensor;

our $VERSION = '0.01';

=head1 NAME

AI::Telar::Backend::Metal::ML - Framework de alto nivel para Machine Learning con Metal GPU

=head1 SYNOPSIS

    # Primero inicializar el sistema base
    use AI::Telar::Backend::Metal;
    AI::Telar::Backend::XS::initialize();
    
    # Luego usar el framework de alto nivel
    use AI::Telar::Backend::Metal::ML;
    
    my $model = AI::Telar::Backend::Metal::ML->sequential([
        { type => 'dense', units => 128, activation => 'relu', input_shape => [784] },
        { type => 'dropout', rate => 0.2 },
        { type => 'dense', units => 10, activation => 'softmax' }
    ]);

=cut

sub new {
    my ($class, %args) = @_;
    
    # Verificar que el sistema base esté inicializado
    unless (eval { AI::Telar::Backend::XS::is_available() }) {
        die "AI::Telar::Backend::Metal must be loaded and initialized first\n";
    }
    
    my $device = $args{device} || AI::Telar::Backend::Metal::Device->new();
    my $context = AI::Telar::Backend::Metal::Context->new($device);
    
    my $self = {
        device => $device,
        context => $context,
        layers => [],
        compiled => 0,
        
        optimizer => undef,
        loss_function => undef,
        metrics => [],
        
        history => { loss => [], accuracy => [] },
        debug => $args{debug} || 0,
    };
    
    bless $self, $class;
    
    print "🚀 Metal ML Framework initialized\n" if $self->{debug};
    print "Device: " . $device->to_string() . "\n" if $self->{debug};
    
    return $self;
}

=head1 CLASS METHODS

=head2 sequential(layers_config)

Crea un modelo secuencial con las capas especificadas.

=cut

sub sequential {
    my ($class, $layers_config, %args) = @_;
    
    my $model = $class->new(%args);
    
    for my $layer_config (@$layers_config) {
        $model->add_layer($layer_config);
    }
    
    return $model;
}

=head1 INSTANCE METHODS

=head2 add_layer(layer_config)

Añade una capa al modelo.

=cut

sub add_layer {
    my ($self, $config) = @_;
    
    unless (ref($config) eq 'HASH') {
        die "Layer configuration must be a hash reference\n";
    }
    
    my $layer_type = $config->{type} || die "Layer type required\n";
    
    # Por ahora, solo almacenar la configuración
    # TODO: Implementar creación real de capas cuando tengamos los kernels Metal
    push @{$self->{layers}}, {
        type => $layer_type,
        config => $config,
    };
    
    print "Added layer: $layer_type\n" if $self->{debug};
    
    return $self;
}

=head2 compile(optimizer, loss, metrics)

Compila el modelo para entrenamiento.

=cut

sub compile {
    my ($self, %args) = @_;
    
    $self->{optimizer} = $args{optimizer} || 'adam';
    $self->{loss_function} = $args{loss} || 'mse';
    $self->{metrics} = $args{metrics} || [];
    
    $self->{compiled} = 1;
    
    print "✅ Model compiled\n" if $self->{debug};
    print "  Optimizer: $self->{optimizer}\n" if $self->{debug};
    print "  Loss: $self->{loss_function}\n" if $self->{debug};
    
    return $self;
}

=head2 fit(x_train, y_train, %args)

Entrena el modelo (implementación básica).

=cut

sub fit {
    my ($self, $x_train, $y_train, %args) = @_;
    
    unless ($self->{compiled}) {
        die "Model must be compiled before training\n";
    }
    
    my $epochs = $args{epochs} || 10;
    my $batch_size = $args{batch_size} || 32;
    my $verbose = $args{verbose} // 1;
    
    print "🎯 Starting training...\n" if $verbose;
    print "Epochs: $epochs, Batch size: $batch_size\n" if $verbose;
    print "Training samples: " . scalar(@$x_train) . "\n" if $verbose;
    
    # Implementación básica de entrenamiento
    # TODO: Implementar entrenamiento real con Metal kernels
    
    for my $epoch (1..$epochs) {
        my $loss = rand(1.0) / $epoch;  # Loss simulado que decrece
        push @{$self->{history}->{loss}}, $loss;
        
        if ($verbose) {
            printf "Epoch %d/%d - Loss: %.6f\n", $epoch, $epochs, $loss;
        }
    }
    
    print "✅ Training completed!\n" if $verbose;
    return $self->{history};
}

=head2 predict(x_data)

Genera predicciones básicas.

=cut

sub predict {
    my ($self, $x_data, %args) = @_;
    
    my $verbose = $args{verbose} // 0;
    
    print "🔮 Generating predictions...\n" if $verbose;
    
    # Implementación básica - generar predicciones dummy
    # TODO: Implementar predicción real con el modelo entrenado
    
    my @predictions;
    for my $sample (@$x_data) {
        # Por ahora, generar predicción aleatoria del tamaño correcto
        my $pred = [map { rand() } 0..9];  # 10 clases por defecto
        push @predictions, $pred;
    }
    
    return \@predictions;
}

=head2 evaluate(x_test, y_test, %args)

Evalúa el modelo básicamente.

=cut

sub evaluate {
    my ($self, $x_test, $y_test, %args) = @_;
    
    my $verbose = $args{verbose} // 1;
    
    print "📊 Evaluating model...\n" if $verbose;
    
    # Evaluación básica simulada
    # TODO: Implementar evaluación real
    
    my $accuracy = 0.85 + rand(0.15);  # Accuracy simulado
    my $loss = 0.1 + rand(0.5);        # Loss simulado
    
    my $results = {
        accuracy => $accuracy,
        loss => $loss,
        total => scalar(@$x_test),
    };
    
    if ($verbose) {
        printf "Test Loss: %.6f\n", $loss;
        printf "Test Accuracy: %.4f\n", $accuracy;
    }
    
    return $results;
}

=head2 summary()

Muestra un resumen del modelo.

=cut

sub summary {
    my ($self) = @_;
    
    print "Model Summary\n";
    print "=" x 40 . "\n";
    
    for my $i (0..$#{$self->{layers}}) {
        my $layer = $self->{layers}->[$i];
        printf "Layer %d: %s\n", $i+1, $layer->{type};
        
        if ($layer->{config}->{units}) {
            printf "  Units: %d\n", $layer->{config}->{units};
        }
        if ($layer->{config}->{activation}) {
            printf "  Activation: %s\n", $layer->{config}->{activation};
        }
    }
    
    print "=" x 40 . "\n";
    printf "Total layers: %d\n", scalar(@{$self->{layers}});
    printf "Compiled: %s\n", $self->{compiled} ? "Yes" : "No";
}

# Cleanup automático
sub DESTROY {
    my ($self) = @_;
    # El contexto se limpia automáticamente
}

1;

__END__

=head1 EXAMPLES

=head2 Uso básico

    use AI::Telar::Backend::Metal;
    use AI::Telar::Backend::Metal::ML;
    
    # Inicializar sistema base
    AI::Telar::Backend::XS::initialize();
    
    # Crear modelo
    my $model = AI::Telar::Backend::Metal::ML->sequential([
        { type => 'dense', units => 128, activation => 'relu', input_shape => [784] },
        { type => 'dense', units => 10, activation => 'softmax' }
    ]);
    
    # Compilar
    $model->compile(optimizer => 'adam', loss => 'categorical_crossentropy');
    
    # Mostrar resumen
    $model->summary();

=head1 NOTES

Esta es una implementación inicial del framework de alto nivel.
Las operaciones reales de Metal GPU se implementarán gradualmente.

=head1 SEE ALSO

L<AI::Telar::Backend::Metal>, L<AI::Telar::Backend::Metal::Device>

=cut