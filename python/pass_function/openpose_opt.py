from pass_function.common_pass import *

__all__ = [
    "YoloSplit",
]

@function_pass(opt_level=1, required=["InferType"])
class YoloSplit:
    """
    split group Conv2DTranspose

    Parameters
    ----------

    Returns
    -------
    pass: FunctionPass
      The pass.
    """


    @do_runing(lambda:True)
    def transform_function(self, func, mod, ctx):

        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)
        class YoloSplitInput(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(YoloSplitInput, self).__init__()
                self.inp = wildcard()
                self.w1 = is_constant()
                self.add1 = is_constant()
                self.conv1 = is_op('nn.conv2d')(self.inp, self.w1)
                self.pattern = is_op('add')(self.conv1, self.add1)
                self.relu = is_op('nn.leaky_relu')(self.pattern)
                self.w2 = is_constant()
                self.add2 = is_constant()
                self.conv2 = is_op('nn.conv2d')(self.relu, self.w2)
                self.pattern = is_op('add')(self.conv2, self.add2)

            def callback(self, pre, post, node_map):
                input_0 = node_map[self.inp][0]
                w1 = node_map[self.w1][0]
                add1 = node_map[self.add1][0]
                conv1 = node_map[self.conv1][0]
                relu = node_map[self.relu][0]
                w2 = node_map[self.w2][0]
                add2 = node_map[self.add2][0]
                conv2 = node_map[self.conv2][0]
                try:
                    input_shape = [i.value for i in input_0.checked_type.shape]
                    w1_shape = [i.value for i in w1.checked_type.shape]
                    add1_shape = [i.value for i in add1.checked_type.shape]
                    w2_shape = [i.value for i in w2.checked_type.shape]
                    add2_shape = [i.value for i in add2.checked_type.shape]
                except:
                    return post
                if input_shape == [1,416,416,3] and w1_shape == [32, 3, 3, 3] and add1_shape == [32] and w2_shape == [64, 3, 3, 32] and add2_shape == [64]:
                    w1_1, w1_2 = relay.split(w1, 2, 0)
                    w2_1, w2_2 = relay.split(w2, 2, 3)
                    add1_const1, add1_const2 = relay.split(add1, 2, 0)
                    relu_params = relu.attrs["alpha"]
                    conv1_1 = relay.nn.conv2d(input_0, w1_1, strides=conv1.attrs["strides"], padding=conv1.attrs["padding"], dilation=conv1.attrs["dilation"],
                                groups=conv1.attrs["groups"], kernel_size=conv1.attrs["kernel_size"],
                                data_layout=conv1.attrs["data_layout"],kernel_layout=conv1.attrs["kernel_layout"],is_depthwise=conv1.attrs["is_depthwise"])
                    conv1_2 = relay.nn.conv2d(input_0, w1_2, strides=conv1.attrs["strides"], padding=conv1.attrs["padding"], dilation=conv1.attrs["dilation"],
                                groups=conv1.attrs["groups"], kernel_size=conv1.attrs["kernel_size"],
                                data_layout=conv1.attrs["data_layout"],kernel_layout=conv1.attrs["kernel_layout"],is_depthwise=conv1.attrs["is_depthwise"])
                    add1_1 = relay.add(conv1_1, add1_const1)
                    add1_2 = relay.add(conv1_2, add1_const2)
                    relu_1 = relay.nn.leaky_relu(add1_1, relu_params)
                    relu_2 = relay.nn.leaky_relu(add1_2, relu_params)
                    conv2_1 = relay.nn.conv2d(relu_1, w2_1, strides=conv2.attrs["strides"], padding=conv2.attrs["padding"], dilation=conv2.attrs["dilation"],
                                groups=conv2.attrs["groups"], channels=conv2.attrs["channels"], kernel_size=conv2.attrs["kernel_size"],
                                data_layout=conv2.attrs["data_layout"],kernel_layout=conv2.attrs["kernel_layout"],is_depthwise=conv2.attrs["is_depthwise"])
                    conv2_2 = relay.nn.conv2d(relu_2, w2_2, strides=conv2.attrs["strides"], padding=conv2.attrs["padding"], dilation=conv2.attrs["dilation"],
                                groups=conv2.attrs["groups"], channels=conv2.attrs["channels"], kernel_size=conv2.attrs["kernel_size"],
                                data_layout=conv2.attrs["data_layout"],kernel_layout=conv2.attrs["kernel_layout"],is_depthwise=conv2.attrs["is_depthwise"])
                    add2_1 = relay.add(conv2_1, add2)
                    out = relay.add(add2_1, conv2_2)
                    return out
                else:
                    return post

        class YoloSplitConcat1(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(YoloSplitConcat1, self).__init__()
                self.input1 = wildcard()
                self.input2 = wildcard()
                self.inputs = is_tuple([self.input1, self.input2])
                self.concat = is_op("concatenate")(self.inputs)
                self.w1 = is_constant()
                self.add1 = is_constant()
                self.conv1 = is_op('nn.conv2d')(self.concat, self.w1)
                self.pattern = is_op('add')(self.conv1, self.add1)

            def callback(self, pre, post, node_map):
                import lyngor
                input1 = node_map[self.input1][0]
                input2 = node_map[self.input2][0]
                concat = node_map[self.concat][0]
                w1 = node_map[self.w1][0]
                add1 = node_map[self.add1][0]
                conv1 = node_map[self.conv1][0]
                try:
                    input1_shape = [i.value for i in input1.checked_type.shape]
                    input2_shape = [i.value for i in input2.checked_type.shape]
                    concat_shape = [i.value for i in concat.checked_type.shape]
                    conv_shape = [i.value for i in conv1.checked_type.shape]
                    w1_shape = [i.value for i in w1.checked_type.shape]
                    add1_shape = [i.value for i in add1.checked_type.shape]
                except:
                    input1_shape = [i for i in lyngor.infer_shape(input1)]
                    input2_shape = [i for i in lyngor.infer_shape(input2)]
                    concat_shape = [i for i in lyngor.infer_shape(concat)]
                    conv_shape = [i for i in lyngor.infer_shape(conv1)]
                    w1_shape = [i for i in lyngor.infer_shape(w1)]
                    add1_shape = [i for i in lyngor.infer_shape(add1)]
                if np.prod(concat_shape) > np.prod(conv_shape) and concat_shape[-1]>input1_shape[-1]:    #增加限制条件，必须是c维度的concat才能拆分卷积inc
                    w1_1, w1_2 = relay.split(w1, [input1_shape[-1]], 3)
                    conv1_1 = relay.nn.conv2d(input1, w1_1, strides=conv1.attrs["strides"], padding=conv1.attrs["padding"], dilation=conv1.attrs["dilation"],
                                groups=conv1.attrs["groups"], channels=conv1.attrs["channels"], kernel_size=conv1.attrs["kernel_size"],
                                data_layout=conv1.attrs["data_layout"],kernel_layout=conv1.attrs["kernel_layout"],is_depthwise=conv1.attrs["is_depthwise"])
                    conv1_2 = relay.nn.conv2d(input2, w1_2, strides=conv1.attrs["strides"], padding=conv1.attrs["padding"], dilation=conv1.attrs["dilation"],
                                groups=conv1.attrs["groups"], channels=conv1.attrs["channels"], kernel_size=conv1.attrs["kernel_size"],
                                data_layout=conv1.attrs["data_layout"],kernel_layout=conv1.attrs["kernel_layout"],is_depthwise=conv1.attrs["is_depthwise"])
                    add1_1 = relay.add(conv1_1, add1)
                    out = relay.add(add1_1, conv1_2)
                    return out
                elif input1_shape == [1,52,52,128] and input2_shape == [1,52,52,256] and concat_shape == [1,52,52,384] and conv_shape == [1, 52, 52, 128] and add1_shape == [128]:
                    w1_1, w1_2 = relay.split(w1, [input1_shape[-1]], 3)
                    conv1_1 = relay.nn.conv2d(input1, w1_1, strides=conv1.attrs["strides"], padding=conv1.attrs["padding"], dilation=conv1.attrs["dilation"],
                                groups=conv1.attrs["groups"], channels=conv1.attrs["channels"], kernel_size=conv1.attrs["kernel_size"],
                                data_layout=conv1.attrs["data_layout"],kernel_layout=conv1.attrs["kernel_layout"],is_depthwise=conv1.attrs["is_depthwise"])
                    conv1_2 = relay.nn.conv2d(input2, w1_2, strides=conv1.attrs["strides"], padding=conv1.attrs["padding"], dilation=conv1.attrs["dilation"],
                                groups=conv1.attrs["groups"], channels=conv1.attrs["channels"], kernel_size=conv1.attrs["kernel_size"],
                                data_layout=conv1.attrs["data_layout"],kernel_layout=conv1.attrs["kernel_layout"],is_depthwise=conv1.attrs["is_depthwise"])
                    add1_1 = relay.add(conv1_1, add1)
                    out = relay.add(add1_1, conv1_2)
                    return out
                else:
                    return post

        class YoloSplitConcat2(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(YoloSplitConcat2, self).__init__()
                self.input1 = wildcard()
                self.input2 = wildcard()
                self.inputs = is_tuple([self.input1, self.input2])
                self.concat = is_op("concatenate")(self.inputs)
                self.w1 = is_constant()
                self.add1 = is_constant()
                self.conv1 = is_op('nn.conv2d')(self.concat, self.w1)
                self.pattern = is_op('add')(self.conv1, self.add1)

            def callback(self, pre, post, node_map):
                input1 = node_map[self.input1][0]
                input2 = node_map[self.input2][0]
                concat = node_map[self.concat][0]
                w1 = node_map[self.w1][0]
                add1 = node_map[self.add1][0]
                conv1 = node_map[self.conv1][0]
                try:
                    input1_shape = [i.value for i in input1.checked_type.shape]
                    input2_shape = [i.value for i in input2.checked_type.shape]
                    concat_shape = [i.value for i in concat.checked_type.shape]
                    conv_shape = [i.value for i in conv1.checked_type.shape]
                    w1_shape = [i.value for i in w1.checked_type.shape]
                    add1_shape = [i.value for i in add1.checked_type.shape]
                except:
                    return post
                if input1_shape == [1,26,26,256] and input2_shape == [1,26,26,512] and concat_shape == [1,26,26,384*2] and conv_shape == [1, 26, 26, 256] and add1_shape == [256]:
                    w1_1, w1_2 = relay.split(w1, [256], 3)
                    conv1_1 = relay.nn.conv2d(input1, w1_1, strides=conv1.attrs["strides"], padding=conv1.attrs["padding"], dilation=conv1.attrs["dilation"],
                                groups=conv1.attrs["groups"], channels=conv1.attrs["channels"], kernel_size=conv1.attrs["kernel_size"],
                                data_layout=conv1.attrs["data_layout"],kernel_layout=conv1.attrs["kernel_layout"],is_depthwise=conv1.attrs["is_depthwise"])
                    conv1_2 = relay.nn.conv2d(input2, w1_2, strides=conv1.attrs["strides"], padding=conv1.attrs["padding"], dilation=conv1.attrs["dilation"],
                                groups=conv1.attrs["groups"], channels=conv1.attrs["channels"], kernel_size=conv1.attrs["kernel_size"],
                                data_layout=conv1.attrs["data_layout"],kernel_layout=conv1.attrs["kernel_layout"],is_depthwise=conv1.attrs["is_depthwise"])
                    add1_1 = relay.add(conv1_1, add1)
                    out = relay.add(add1_1, conv1_2)
                    return out
                else:
                    return post

        func = YoloSplitInput().rewrite(func)
        func = relay.frontend.common.infer_type(func)
        func = YoloSplitConcat1().rewrite(func)
        func = relay.frontend.common.infer_type(func)
        func = YoloSplitConcat2().rewrite(func)
        return func
