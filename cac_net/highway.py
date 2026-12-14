import keras
from keras import backend as K
from keras.layers import Dense, Activation, Multiply, Add, Lambda, Layer
from keras import initializers
class Highway(Layer):
    def __init__(self, units = None, name = None, activation = 'relu', transform_activation = 'sigmoid', transform_gate_bias =-2.0, **kwargs):
        super().__init__(name = name, **kwargs)
        self.units = units
        self.activation = keras.activations.get(activation)

        self.transform_activation = keras.activations.get(transform_activation)

        self.transform_gate_bias = transform_gate_bias
        # self.name = name

    def build(self, input_shape):
        in_units = int(input_shape[-1])
        out_units = in_units if self.units is None else int(self.unit)
        self.H = Dense(out_units, activation=self.activation, name=f"{self.name}_H")
        self.T = Dense(
            out_units,
            activation=self.transform_activation,
            bias_initializer=initializers.Constant(self.transform_gate_bias),
            name=f"{self.name}_T"
        )
        self.needs_projection = (in_units != out_units)
        self.P = Dense(out_units, name=f"{self.name}_P") if self.needs_projection else None
        super().build(input_shape)
        
    def call (self, inputs):
        H = self.H(inputs)
        T = self.T(inputs)
        C = 1.0 - T
        P = self.P(inputs) if self.needs_projection else inputs
        return H*T + P*C
    # def highway_layer(value, activation = 'relu', transform_gate_bias =-2.0):
    #     dim = K.int_shape(value)[-1]
    #     t = Dense(
    #         dim,
    #         activation='sigmoid',
    #         bias_initializer=initializers.Constant(transform_gate_bias),
    #         name = 'transform_gate'
    #     )(value)

    #     c = Lambda(lambda x: 1.0 - x, name = 'carry_gate')(t)
    #     h = Dense(dim, activation=activation, name = 'H')(value)
    #     return Add(name = 'highway_out')( Multiply()[t, h], Multiply()[c, value])
