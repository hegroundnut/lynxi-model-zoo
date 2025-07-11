from pass_function.common_pass import *

__all__ = [
       "OptYolov5",
]

@function_pass(opt_level=1, required=["InferType"])
class OptYolov5:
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
                self.bias3 = is_constant()

                self.weight4 = is_constant()
                self.bias4 = is_constant()

                # right graph
                self.conv0 = is_op('nn.conv2d')(self.inp, self.weight0)
                self.add0 = is_op('add')(self.conv0, self.bias0)
                self.sigmoid0 = is_op('sigmoid')(self.add0)
                self.mul0 = is_op('multiply')(self.add0, self.sigmoid0)

                self.conv1 = is_op('nn.conv2d')(self.mul0, self.weight1)
                self.add1 = is_op('add')(self.conv1, self.bias1)
                self.sigmoid1 = is_op('sigmoid')(self.add1)
                self.mul1 = is_op('multiply')(self.add1, self.sigmoid1)

                self.conv2 = is_op('nn.conv2d')(self.mul1, self.weight2)
                self.add2 = is_op('add')(self.conv2, self.bias2)
                self.sigmoid2 = is_op('sigmoid')(self.add2)
                self.mul2 = is_op('multiply')(self.add2, self.sigmoid2)

                self.addt = is_op('add')(self.mul0, self.mul2)

                # left graph
                self.conv3 = is_op('nn.conv2d')(self.inp, self.weight3)
                self.add3 = is_op('add')(self.conv3, self.bias3)
                self.sigmoid3 = is_op('sigmoid')(self.add3)
                self.mul3 = is_op('multiply')(self.add3, self.sigmoid3)

                self.tuple = is_tuple([self.addt, self.mul3])
                self.concat = is_op('concatenate')(self.tuple)

                self.conv4 = is_op('nn.conv2d')(self.concat, self.weight4)
                self.out = is_op('add')(self.conv4, self.bias4)

                self.pattern = self.out

            def callback(self, pre, post, node_map):
                input_0 = node_map[self.inp][0]
                input_shape = infer_shape(input_0)
                output_shape = infer_shape(post)
                print('----------------mergeConv2d---------------------')

                weight0 = node_map[self.weight0][0]
                weight3 = node_map[self.weight3][0]

                bias0 = node_map[self.bias0][0]
                bias3 = node_map[self.bias3][0]

                new_weight = np.concatenate([weight0.data.asnumpy(),weight3.data.asnumpy()],0)
                new_bias = np.concatenate([bias0.data.asnumpy(),bias3.data.asnumpy()],0)

                new_conv = relay.nn.conv2d(input_0, relay.const(new_weight,new_weight.dtype),kernel_size=[1,1],data_layout='NHWC',kernel_layout='OHWI')

                new_add = relay.add(new_conv, relay.const(new_bias, new_bias.dtype))

                new_sigmoid0 = relay.sigmoid(new_add)
                new_mul0 = relay.multiply(new_add, new_sigmoid0)

                dat_shape = infer_shape(new_mul0)
                left_conv = relay.strided_slice(new_mul0, [0,0,0,0],[dat_shape[0],dat_shape[1],dat_shape[2],dat_shape[3]//2], [1,1,1,1])

                # left
                conv1 = node_map[self.conv1][0]
                weight1 = node_map[self.weight1][0]
                bias1 = node_map[self.bias1][0]

                new_conv1 = relay.nn.conv2d(left_conv, weight1,
                                            strides=conv1.attrs['strides'],
                                            padding=conv1.attrs['padding'],
                                            dilation=conv1.attrs['dilation'],
                                            groups=conv1.attrs['groups'],
                                            channels=conv1.attrs['channels'],
                                            kernel_size=conv1.attrs['kernel_size'],
                                            data_layout=conv1.attrs['data_layout'],
                                            kernel_layout=conv1.attrs['kernel_layout'],
                                            out_layout=conv1.attrs['out_layout'],
                                            out_dtype=conv1.attrs['out_dtype'],
                                            is_depthwise=conv1.attrs['is_depthwise'],
                                            )
                new_add1 = relay.add(new_conv1, bias1)
                new_sigmoid1 = relay.sigmoid(new_add1)
                new_mul1 = relay.multiply(new_add1, new_sigmoid1)

                conv2 = node_map[self.conv2][0]
                weight2 = node_map[self.weight2][0]
                bias2 = node_map[self.bias2][0]

                new_conv2 = relay.nn.conv2d(new_mul1, weight2,
                                            strides=conv2.attrs['strides'],
                                            padding=conv2.attrs['padding'],
                                            dilation=conv2.attrs['dilation'],
                                            groups=conv2.attrs['groups'],
                                            channels=conv2.attrs['channels'],
                                            kernel_size=conv2.attrs['kernel_size'],
                                            data_layout=conv2.attrs['data_layout'],
                                            kernel_layout=conv2.attrs['kernel_layout'],
                                            out_layout=conv2.attrs['out_layout'],
                                            out_dtype=conv2.attrs['out_dtype'],
                                            is_depthwise=conv2.attrs['is_depthwise'],
                                            )
                new_add2 = relay.add(new_conv2, bias2)
                new_sigmoid2 = relay.sigmoid(new_add2)
                new_mul2 = relay.multiply(new_add2, new_sigmoid2)


                # w0(x1 + x0[0:1]) + w1(x0[1:2]) -> [w0:W][x1:x0]
                conv4 = node_map[self.conv4][0]
                weight4 = node_map[self.weight4][0].data.asnumpy()
                new_conv_input = relay.concatenate([new_mul2, new_mul0], axis=-1)

                temp_weight = weight4[:,:,:,:weight4.shape[-1]//2]

                new_weight = relay.const(np.concatenate([temp_weight, weight4], axis=-1))
                new_conv4 = relay.nn.conv2d(new_conv_input, new_weight,
                                            strides=conv4.attrs['strides'],
                                            padding=conv4.attrs['padding'],
                                            dilation=conv4.attrs['dilation'],
                                            groups=conv4.attrs['groups'],
                                            channels=conv4.attrs['channels'],
                                            kernel_size=conv4.attrs['kernel_size'],
                                            data_layout=conv4.attrs['data_layout'],
                                            kernel_layout=conv4.attrs['kernel_layout'],
                                            out_layout=conv4.attrs['out_layout'],
                                            out_dtype=conv4.attrs['out_dtype'],
                                            is_depthwise=conv4.attrs['is_depthwise'],
                                            )
                new_add_const = relay.add(new_conv4,node_map[self.bias4][0])
                return new_add_const

        class mergeBranch(tvm.relay.ExprMutator):
            def visit_call(self, call):

                if call.op == tvm.relay.op.get("add") :
                    if isinstance(call.args[0], tvm.relay.expr.Call) and call.args[0].op == tvm.relay.op.get("nn.conv2d") and \
                        isinstance(call.args[1], tvm.relay.expr.Constant) :
                            conv0 = call.args[0]
                            add_const0 = call.args[1]
                            if isinstance(conv0.args[0], tvm.relay.expr.Call) and conv0.args[0].op == tvm.relay.op.get("concatenate") and \
                                isinstance(conv0.args[1], tvm.relay.expr.Constant) :
                                concat0 = conv0.args[0]
                                conv0_weight = conv0.args[1]
                                if isinstance(concat0.args[0], tvm.relay.expr.Tuple):
                                    tuple0 = concat0.args[0]
                                    if isinstance(tuple0[0], tvm.relay.expr.Call) and tuple0[0].op == tvm.relay.op.get("multiply") and \
                                        isinstance(tuple0[1], tvm.relay.expr.Call) and tuple0[1].op == tvm.relay.op.get("multiply"):
                                            mul0 = tuple0[0]
                                            mul1 = tuple0[1]
                                            if isinstance(mul0.args[0], tvm.relay.expr.Call) and mul0.args[0].op == tvm.relay.op.get("add") and \
                                                isinstance(mul0.args[1], tvm.relay.expr.Call) and mul0.args[1].op == tvm.relay.op.get("sigmoid") and \
                                                    isinstance(mul1.args[0], tvm.relay.expr.Call) and mul1.args[0].op == tvm.relay.op.get("add") and \
                                                        isinstance(mul1.args[1], tvm.relay.expr.Call) and mul1.args[1].op == tvm.relay.op.get("sigmoid"):
                                                            add0 = mul0.args[0]
                                                            add1 = mul1.args[0]
                                                            if isinstance(add0.args[0], tvm.relay.expr.Call) and add0.args[0].op == tvm.relay.op.get("nn.conv2d") and \
                                                                isinstance(add0.args[1], tvm.relay.expr.Constant) and isinstance(add1.args[1], tvm.relay.expr.Constant):
                                                                    bias0 = add0.args[1]
                                                                    bias1 = add1.args[1]
                                                                    conv1 = add0.args[0]
                                                                    if isinstance(conv1.args[0], tvm.relay.expr.Call) and conv1.args[0].op == tvm.relay.op.get("multiply") and \
                                                                        isinstance(conv1.args[1], tvm.relay.expr.Constant):
                                                                            mul2 = conv1.args[0]
                                                                            conv1_weight = conv1.args[1]
                                                                            if isinstance(mul2.args[0], tvm.relay.expr.Call) and mul2.args[0].op == tvm.relay.op.get("add") and \
                                                                                isinstance(mul2.args[1], tvm.relay.expr.Call) and mul2.args[1].op == tvm.relay.op.get("sigmoid"):
                                                                                    add2 = mul2.args[0]
                                                                                    if isinstance(add2.args[0], tvm.relay.expr.Call) and add2.args[0].op == tvm.relay.op.get("nn.conv2d") and \
                                                                                        isinstance(add2.args[1], tvm.relay.expr.Constant):
                                                                                            bias2 = add2.args[1]
                                                                                            conv2 = add2.args[0]
                                                                                            if isinstance(conv2.args[0], tvm.relay.expr.Call) and conv2.args[0].op == tvm.relay.op.get("multiply") and \
                                                                                                isinstance(conv2.args[1], tvm.relay.expr.Constant):
                                                                                                    mul3 = conv2.args[0]
                                                                                                    conv2_weight = conv2.args[1]
                                                                                                    if isinstance(mul3.args[0], tvm.relay.expr.Call) and mul3.args[0].op == tvm.relay.op.get("add") and \
                                                                                                        isinstance(mul3.args[1], tvm.relay.expr.Call) and mul3.args[1].op == tvm.relay.op.get("sigmoid"):
                                                                                                            add3 = mul3.args[0]
                                                                                                            if isinstance(add3.args[0], tvm.relay.expr.Call) and add3.args[0].op == tvm.relay.op.get("add") and \
                                                                                                                isinstance(add3.args[1], tvm.relay.expr.Constant) and \
                                                                                                                    isinstance(add1.args[0], tvm.relay.expr.Call) and add1.args[0].op == tvm.relay.op.get("add"):
                                                                                                                        add4 = add1.args[0]
                                                                                                                        add5 = add3.args[0]
                                                                                                                        if isinstance(add4.args[0], tvm.relay.expr.Call) and add4.args[0].op == tvm.relay.op.get("image.resize") and \
                                                                                                                            isinstance(add5.args[0], tvm.relay.expr.Call) and add5.args[0].op == tvm.relay.op.get("image.resize") and \
                                                                                                                                isinstance(add4.args[1], tvm.relay.expr.Call) and add4.args[1].op == tvm.relay.op.get("nn.conv2d") and \
                                                                                                                                    isinstance(add5.args[1], tvm.relay.expr.Call) and add5.args[1].op == tvm.relay.op.get("nn.conv2d"):
                                                                                                                                        conv3 = add4.args[1]
                                                                                                                                        conv4 = add5.args[1]
                                                                                                                                        image_resize0 = add4.args[0]
                                                                                                                                        image_resize1 = add5.args[0]
                                                                                                                                        if isinstance(conv3.args[0], tvm.relay.expr.Call) and conv3.args[0].op == tvm.relay.op.get("multiply") and \
                                                                                                                                            isinstance(conv4.args[0], tvm.relay.expr.Call) and conv4.args[0].op == tvm.relay.op.get("multiply") and conv3.args[0] == conv4.args[0] and \
                                                                                                                                                isinstance(image_resize0.args[0], tvm.relay.expr.Call) and image_resize0.args[0].op == tvm.relay.op.get("nn.conv2d") and \
                                                                                                                                                    isinstance(image_resize1.args[0], tvm.relay.expr.Call) and image_resize1.args[0].op == tvm.relay.op.get("nn.conv2d"):
                                                                                                                                                        conv5 = image_resize0.args[0]
                                                                                                                                                        conv6 = image_resize1.args[0]
                                                                                                                                                        if isinstance(conv5.args[0], tvm.relay.expr.Call) and conv5.args[0].op == tvm.relay.op.get("multiply") and \
                                                                                                                                                            isinstance(conv6.args[0], tvm.relay.expr.Call) and conv6.args[0].op == tvm.relay.op.get("multiply") and conv5.args[0] == conv6.args[0]:
                                                                                                                                                                input0 = conv3.args[0]
                                                                                                                                                                input1 = conv5.args[0]

                                                                                                                                                                new_image_resize = relay.image.resize(
                                                                                                                                                                    input1,
                                                                                                                                                                    image_resize0.attrs['size'],
                                                                                                                                                                    image_resize0.attrs['layout'],
                                                                                                                                                                    image_resize0.attrs['method'],
                                                                                                                                                                    image_resize0.attrs['coordinate_transformation_mode'],
                                                                                                                                                                    image_resize0.attrs['out_dtype'],)
                                                                                                                                                                conv5_weight = conv5.args[1].data.asnumpy()
                                                                                                                                                                conv6_weight = conv6.args[1].data.asnumpy()

                                                                                                                                                                new_weight0 = np.concatenate([conv6_weight,conv5_weight],0)

                                                                                                                                                                conv3_weight = conv3.args[1].data.asnumpy()
                                                                                                                                                                conv4_weight = conv4.args[1].data.asnumpy()

                                                                                                                                                                new_weight1 = np.concatenate([conv4_weight,conv3_weight],0)

                                                                                                                                                                new_weight2 = np.concatenate([new_weight0,new_weight1],-1)

                                                                                                                                                                new_input0 = relay.concatenate([new_image_resize, input0], -1)

                                                                                                                                                                new_conv0 = relay.nn.conv2d(
                                                                                                                                                                    new_input0,
                                                                                                                                                                    relay.const(new_weight2),
                                                                                                                                                                    data_layout=conv3.attrs['data_layout'],
                                                                                                                                                                    kernel_layout=conv3.attrs['kernel_layout'],
                                                                                                                                                                    out_layout=conv3.attrs['out_layout'],
                                                                                                                                                                )

                                                                                                                                                                bias1 = bias1.data.asnumpy().reshape(1,-1)
                                                                                                                                                                bias3 = add3.args[1].data.asnumpy().reshape(1,-1)
                                                                                                                                                                new_bias0 = np.concatenate([bias3,bias1], -1)
                                                                                                                                                                new_bias0 = new_bias0.reshape(-1)

                                                                                                                                                                new_add1 = relay.add(new_conv0, relay.const(new_bias0))

                                                                                                                                                                new_sigmoid0 = relay.sigmoid(new_add1)

                                                                                                                                                                new_mul0 = relay.multiply(new_add1, new_sigmoid0)

                                                                                                                                                                split0 = relay.split(new_mul0, 2, -1)

                                                                                                                                                                new_conv2 = relay.nn.conv2d(split0[0],
                                                                                                                                                                                            conv2.args[1],
                                                                                                                                                                                            strides=conv2.attrs['strides'],
                                                                                                                                                                                            padding=conv2.attrs['padding'],
                                                                                                                                                                                            dilation=conv2.attrs['dilation'],
                                                                                                                                                                                            groups=conv2.attrs['groups'],
                                                                                                                                                                                            channels=conv2.attrs['channels'],
                                                                                                                                                                                            kernel_size=conv2.attrs['kernel_size'],
                                                                                                                                                                                            data_layout=conv2.attrs['data_layout'],
                                                                                                                                                                                            kernel_layout=conv2.attrs['kernel_layout'],
                                                                                                                                                                                            out_layout=conv2.attrs['out_layout'],)
                                                                                                                                                                new_add2 = relay.add(new_conv2, add2.args[1])

                                                                                                                                                                new_sigmoid1 = relay.sigmoid(new_add2)
                                                                                                                                                                new_mul1 = relay.multiply(new_add2, new_sigmoid1)

                                                                                                                                                                new_conv3 = relay.nn.conv2d(new_mul1,
                                                                                                                                                                                            conv1.args[1],
                                                                                                                                                                                            strides=conv1.attrs['strides'],
                                                                                                                                                                                            padding=conv1.attrs['padding'],
                                                                                                                                                                                            dilation=conv1.attrs['dilation'],
                                                                                                                                                                                            groups=conv1.attrs['groups'],
                                                                                                                                                                                            channels=conv1.attrs['channels'],
                                                                                                                                                                                            kernel_size=conv1.attrs['kernel_size'],
                                                                                                                                                                                            data_layout=conv1.attrs['data_layout'],
                                                                                                                                                                                            kernel_layout=conv1.attrs['kernel_layout'],
                                                                                                                                                                                            out_layout=conv1.attrs['out_layout'],)
                                                                                                                                                                new_add3 = relay.add(new_conv3, add0.args[1])

                                                                                                                                                                new_sigmoid2 = relay.sigmoid(new_add3)
                                                                                                                                                                new_mul2 = relay.multiply(new_add3, new_sigmoid2)

                                                                                                                                                                new_concat0 = relay.concatenate([new_mul2, split0[1]],-1)

                                                                                                                                                                new_conv4 = relay.nn.conv2d(new_concat0,
                                                                                                                                                                                            conv0.args[1],
                                                                                                                                                                                            strides=conv0.attrs['strides'],
                                                                                                                                                                                            padding=conv0.attrs['padding'],
                                                                                                                                                                                            dilation=conv0.attrs['dilation'],
                                                                                                                                                                                            groups=conv0.attrs['groups'],
                                                                                                                                                                                            channels=conv0.attrs['channels'],
                                                                                                                                                                                            kernel_size=conv0.attrs['kernel_size'],
                                                                                                                                                                                            data_layout=conv0.attrs['data_layout'],
                                                                                                                                                                                            kernel_layout=conv0.attrs['kernel_layout'],
                                                                                                                                                                                            out_layout=conv0.attrs['out_layout'],)

                                                                                                                                                                out = relay.add(new_conv4, call.args[1])
                                                                                                                                                                return self.visit(out)

                new_fn = self.visit(call.op)
                new_args = [self.visit(arg) for arg in call.args]
                return tvm.relay.Call(new_fn, new_args, call.attrs)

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
        func = mergeBranch().visit(func)
        func = optOutputs().rewrite(func)
        return func
