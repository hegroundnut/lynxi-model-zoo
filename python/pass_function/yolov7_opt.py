from pass_function.common_pass import *

__all__ = [
       "OptYolov7",
]

@function_pass(opt_level=1, required=["InferType"])
class OptYolov7:
    def __init__(self):
        pass
    def transform_function(self, func, mod, ctx):
        class mergeConv2d(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(mergeConv2d, self).__init__()
                # Data
                self.inp = wildcard()
                self.weight0 = is_constant()
                self.bias0 = is_constant()

                self.weight1 = is_constant()
                self.bias1 = is_constant()

                self.weight2 = is_constant()
                self.bias2 = is_constant()

                self.weight3 = is_constant()

                # right graph
                self.conv0 = is_op('nn.conv2d')(self.inp, self.weight0)
                self.add0 = is_op('add')(self.conv0, self.bias0)
                self.leaky_relu0 = is_op('nn.leaky_relu')(self.add0)

                self.conv1 = is_op('nn.conv2d')(self.leaky_relu0, self.weight1)
                self.add1 = is_op('add')(self.conv1, self.bias1)

                self.conv2 = is_op('nn.conv2d')(self.inp, self.weight2)
                self.add2 = is_op('add')(self.conv2, self.bias2)
                self.leaky_relu2 = is_op('nn.leaky_relu')(self.add2)

                self.conv3 = is_op('nn.conv2d')(self.leaky_relu2, self.weight3)

                self.out = is_op('add')(self.add1, self.conv3)

                self.pattern = self.out

            def callback(self, pre, post, node_map):
                input_0 = node_map[self.inp][0]
                input_shape = infer_shape(input_0)
                output_shape = infer_shape(post)

                weight0 = node_map[self.weight0][0]
                weight2 = node_map[self.weight2][0]

                bias0 = node_map[self.bias0][0]
                bias2 = node_map[self.bias2][0]

                new_weight0 = np.concatenate([weight0.data.asnumpy(),weight2.data.asnumpy()],0)
                new_bias0 = np.concatenate([bias0.data.asnumpy(),bias2.data.asnumpy()],0)

                conv0 = node_map[self.conv0][0]

                new_conv0 = relay.nn.conv2d(input_0,
                                           relay.const(new_weight0,new_weight0.dtype),
                                           strides=conv0.attrs['strides'],
                                           padding=conv0.attrs['padding'],
                                           dilation=conv0.attrs['dilation'],
                                           kernel_size=conv0.attrs['kernel_size'],
                                           data_layout=conv0.attrs['data_layout'],
                                           kernel_layout=conv0.attrs['kernel_layout'],
                                           out_dtype=conv0.attrs['out_dtype'],
                                           is_depthwise=conv0.attrs['is_depthwise'])

                new_add0 = relay.add(new_conv0, relay.const(new_bias0, new_bias0.dtype))

                new_leaky_relu0 = relay.nn.leaky_relu(new_add0, node_map[self.leaky_relu2][0].attrs['alpha'])

                weight1 = node_map[self.weight1][0]
                weight3 = node_map[self.weight3][0]

                bias1 = node_map[self.bias1][0]


                new_weight1 = np.concatenate([weight1.data.asnumpy(),weight3.data.asnumpy()],-1)
                conv1 = node_map[self.conv1][0]

                new_conv1 = relay.nn.conv2d(new_leaky_relu0,
                                           relay.const(new_weight1,new_weight1.dtype),
                                           strides=conv1.attrs['strides'],
                                           padding=conv1.attrs['padding'],
                                           dilation=conv1.attrs['dilation'],
                                           kernel_size=conv1.attrs['kernel_size'],
                                           data_layout=conv1.attrs['data_layout'],
                                           kernel_layout=conv1.attrs['kernel_layout'],
                                           out_dtype=conv1.attrs['out_dtype'],
                                           is_depthwise=conv1.attrs['is_depthwise'])
                new_out = relay.add(new_conv1, bias1)

                return new_out
        class optOutputs(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(optOutputs, self).__init__()
                # Data
                self.inp = wildcard()

                self.alph0 = is_constant()
                self.bias0 = is_constant()

                self.alph1 = is_constant()
                self.alph3 = is_constant()

                # graph
                self.split0 = is_op("split")(self.inp)
                self.tuple0 = TupleGetItemPattern(self.split0, 0)
                self.tuple1 = TupleGetItemPattern(self.split0, 1)
                self.tuple2 = TupleGetItemPattern(self.split0, 2)

                self.mul0 = is_op("multiply")(self.tuple0, self.alph0)
                self.add0 = is_op("add")(self.mul0, self.bias0)

                self.mul1 = is_op("multiply")(self.tuple1, self.alph1)
                self.mul2 = is_op("multiply")(self.mul1, self.mul1)
                self.mul3 = is_op("multiply")(self.mul2, self.alph3)

                self.tuple = is_tuple([self.add0, self.mul3, self.tuple2])

                self.pattern = is_op('concatenate')(self.tuple)

            def callback(self, pre, post, node_map):
                input_0 = node_map[self.inp][0]
                input_shape = infer_shape(input_0)
                output_shape = infer_shape(post)

                split0 = node_map[self.split0][0]
                new_split0 = relay.split(input_0, indices_or_sections=split0.attrs['indices_or_sections'], axis=split0.attrs['axis'])

                tuple0 = new_split0[0]
                tuple0_shape = infer_shape(tuple0)
                alph0 = node_map[self.alph0][0].data.asnumpy()[0]
                bias0 = node_map[self.bias0][0].data.asnumpy().reshape(1, 1, tuple0_shape[1] // 4, 24)

                new_reshape0 = relay.reshape(tuple0, [1, 1, tuple0_shape[1] // 4, 24])
                new_mul0 = relay.multiply(new_reshape0, relay.const(alph0))
                new_add0 = relay.add(new_mul0, relay.const(bias0))
                new_add0 = relay.reshape(new_add0, tuple0_shape)

                tuple1 = new_split0[1]
                alph1 = node_map[self.alph1][0]
                alph3 = node_map[self.alph3][0]

                new_reshape1 = relay.reshape(tuple1, [1, 1, tuple0_shape[1] // 4, 24])
                pow0 = relay.multiply(new_reshape1, new_reshape1)

                new_alph3 = alph1.data.asnumpy()*alph1.data.asnumpy()*alph3.data.asnumpy()
                new_alph3 = new_alph3.reshape(1, 1, tuple0_shape[1] // 4, 24)

                new_alph3 = relay.const(new_alph3, new_alph3.dtype)

                new_mul3 = relay.multiply(pow0, new_alph3)

                new_mul3 = relay.reshape(new_mul3, tuple0_shape)

                tuple2 = new_split0[2]

                new_concat = relay.concatenate([new_add0, new_mul3, tuple2], axis=3)

                return new_concat

        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)
        func = mergeConv2d().rewrite(func)
        func = optOutputs().rewrite(func)
        return func