# -*- coding: utf-8 -*-
"""
Functions to assist with mask management (removing padding tokens).

@author: MEASURE_A
"""
import keras

from keras import ops as K
from keras import backend as B   # backend has floatx()

from keras.layers import Lambda
from keras.layers import multiply
from keras.saving import register_keras_serializable



def mask_from_field_indicator_seq(field_sequence, start_index, end_index):
    """ Used for single sequence inputs. Can be used to mask OIICS narratives
        from SOC output layers, and vice versa. 
        start_index = field index of first unmasked field (should be a slice index)
        end_index = field index of last unmasked field (should be a slice index)
    """
    # field_sequence is [n_batch, n_steps, n_fields]
    # fields are indicated a value of 1 if field is present 0 otherwise
    # max will therefore be 1 if a field between start_index and end_index is present
    mask = Lambda(lambda x: keras.ops.max(x[:, :, start_index: end_index], axis=-1))(field_sequence)
    return mask

@register_keras_serializable(package="custom", name="make_bool_mask")
def make_bool_mask(x):
    return keras.ops.not_equal(keras.ops.cast(x, "float32")[..., 0], 0.0)

@register_keras_serializable(package="custom", name="to_float_mask")
def to_float_mask(m):
    return keras.ops.cast(m, "float32")

def mask_from_embedded_seq(input_sequence):
    # [n_batch, n_steps, n_hidden]
    # identify the batch steps with 0.0 as the first hidden_value
    bool_mask = Lambda(make_bool_mask, dtype="bool", name="bool_mask")(input_sequence)
    # bool_mask = Lambda(
    #     lambda x: K.not_equal(K.cast(x, "float32")[..., 0], 0.0),
    #     output_shape=lambda s: s[:-1], # tells Keras that slicing [..., 0] removes the last axis
    #     dtype = 'bool', # on the first Lambda matches K.not_equal's output; 
    #     name = 'bool_mask'
    #     )(input_sequence)
    # bool_mask is [n_batch, n_steps] boolean matrix
    
    # float_mask = Lambda(
    #     lambda x, **_: K.cast(x, B.floatx()),  # the second casts to the float dtype.
    #     output_shape= lambda s: s,
    #     name = 'float_mask'
        
    #     )(bool_mask)
    float_mask = Lambda(to_float_mask, dtype="float32", name="float_mask")(bool_mask)

    return float_mask

def masked_seq(input_sequence, mask):
    """ input_sequence - [n_batch, n_steps, n_hidden]
        mask - [n_batch, n_steps]
        output - [n_batch, n_steps, n_hidden] with masked steps zeroed out
    """
    # # repeat the 1's and 0's along a new dimension (at position 1)
    # repeated_mask = Lambda(K_repeat, arguments={'n_hidden': input_sequence.shape[-1].value})(mask)
    # # reshufles the mask so that the repeated values are moved to the last dimension
    # permuted_mask = Lambda(lambda x: K.permute_dimensions(x, [0, 2, 1]))(repeated_mask)
    # masked_sequence = multiply([input_sequence, permuted_mask])
    m = keras.ops.cast(mask, input_sequence.dtype)
    m3 = keras.ops.expand_dims(m, -1)
    return input_sequence*m3
    
# possibly unnecessary but I did this so I could save the models, wasn't working otherwise
def K_repeat(x, n_hidden):
    return keras.ops.repeat(x, n_hidden)