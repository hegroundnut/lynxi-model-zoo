from pass_function.common_pass import *

__all__ = [
   "YoloSplit_add",
]

@function_pass(opt_level=1, required=["InferType"])
class YoloSplit_add:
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
        class YoloSplitInput_add(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(YoloSplitInput_add, self).__init__()
                self.inp = is_constant()
                self.input1 = wildcard()
                self.input2 = wildcard()

                self.add_const = is_constant()

                self.split0 = is_op("split")(self.inp)
                self.tuple0 = is_tuple_get_item(self.split0, 0)
                self.conv1 = is_op('nn.conv2d')(self.input1, self.tuple0)

                self.tuple1 = is_tuple_get_item(self.split0, 1)
                self.conv2 = is_op('nn.conv2d')(self.input2, self.tuple1)

                self.add1 = is_op('add')(self.conv1, self.add_const)
                self.add2 = is_op('add')(self.conv2, self.add1)
                self.pattern = self.add2                

            def callback(self, pre, post, node_map):
                input_0 = node_map[self.inp][0]
                input_1 = node_map[self.input1][0]
                input_2 = node_map[self.input2][0]

                add_c= node_map[self.add_const][0]

                conv1 = node_map[self.conv1][0]
                conv2 = node_map[self.conv2][0]
                
                data1 = input_0.data.asnumpy()
                new_inp1 = data1[:, :, :, 0:64]
                new_inp2 = data1[:, :, :, 64:96]
                new_inp1 = relay.Constant(tvm.nd.array(new_inp1))
                new_inp2 = relay.Constant(tvm.nd.array(new_inp2))

                new_conv1 = relay.nn.conv2d(input_1, new_inp1, strides=conv1.attrs["strides"], padding=conv1.attrs["padding"], dilation=conv1.attrs["dilation"],
                                groups=conv1.attrs["groups"], kernel_size=conv1.attrs["kernel_size"],
                                data_layout=conv1.attrs["data_layout"],kernel_layout=conv1.attrs["kernel_layout"],is_depthwise=conv1.attrs["is_depthwise"])
                new_conv2 = relay.nn.conv2d(input_2, new_inp2, strides=conv2.attrs["strides"], padding=conv2.attrs["padding"], dilation=conv2.attrs["dilation"],
                                groups=conv2.attrs["groups"], channels=conv2.attrs["channels"], kernel_size=conv2.attrs["kernel_size"],
                                data_layout=conv2.attrs["data_layout"],kernel_layout=conv2.attrs["kernel_layout"],is_depthwise=conv2.attrs["is_depthwise"])

                new_add1 = relay.add(new_conv1, add_c)
                new_add2 = relay.add(new_conv2, new_add1)

                return new_add2

        func = YoloSplitInput_add().rewrite(func)
        return func  
