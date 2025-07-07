from pass_function.common_pass import *

__all__ = [
    "OptOCR_det",
]

@function_pass(opt_level=1, required=["InferType"])
class OptOCR_det:
    def transform_function(self, func, mod, ctx):
        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)
        class rmconcat(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(rmconcat, self).__init__()
                # Data
                self.var0 = wildcard()
                self.var1 = wildcard()
                self.var2 = wildcard()
                self.var3 = wildcard()
                self.weight = is_constant()
                self.add_const = is_constant()

                # graph
                self.tuple = is_tuple([self.var0, self.var1, self.var2, self.var3])
                self.concat = is_op("concatenate")(self.tuple)
                self.conv = is_op('nn.conv2d')(self.concat, self.weight)
                self.add_bias = is_op('add')(self.conv, self.add_const)
                self.relu = is_op('nn.relu')(self.add_bias)

                self.pattern = self.relu

            def split_const(self, expr, split_num, axis):
                constData = expr.data.asnumpy()
                new_const = np.split(constData, indices_or_sections=split_num, axis=axis)
                split_list = [relay.const(const, constData.dtype) for const in new_const]
                return split_list

            def callback(self, pre, post, node_map):
                resize0 = node_map[self.var0][0]
                resize1 = node_map[self.var1][0]
                resize2 = node_map[self.var2][0]
                add = node_map[self.var3][0]

                call = node_map[self.conv][0]
                weight = node_map[self.weight][0]
                add_const = node_map[self.add_const][0]
                split_num = 4
                new_w = self.split_const(weight, split_num=split_num, axis=call.attrs["kernel_layout"].index('I'))
                new_in = (resize0, resize1, resize2, add)
                for i in range(split_num):
                    new_conv = relay.nn.conv2d(new_in[i], new_w[i], strides=call.attrs["strides"], padding=call.attrs["padding"],
                                            dilation=call.attrs["dilation"], kernel_size=call.attrs["kernel_size"],
                                            data_layout=call.attrs["data_layout"], kernel_layout=call.attrs["kernel_layout"],
                                            is_depthwise=call.attrs["is_depthwise"], groups=call.attrs["groups"], out_dtype=call.attrs["out_dtype"])
                    if i == 0:
                        new_out = new_conv
                    else:
                        new_out = relay.add(new_out, new_conv)
                new_add = relay.add(new_out, add_const)
                new_relu = relay.nn.relu(new_add)
                return new_relu

        class pass2(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(pass2, self).__init__()
                # Data
                self.var0 = wildcard()
                self.var1 = wildcard()

                # graph
                self.mul = is_op('multiply')(self.var0, self.var1)
                self.add = is_op('add')(self.var0, self.mul)

                self.pattern = self.add

            def callback(self, pre, post, node_map):
                input0 = node_map[self.var0][0]
                input1 = node_map[self.var1][0]
                shape1 = relay.frontend.common.infer_shape(input1)
                ones = relay.const(np.ones(shape1).astype("float32"))
                new_add = relay.add(input1, ones)
                new_mul = relay.multiply(input0, new_add)
                return new_mul

        func = rmconcat().rewrite(func)
        func = pass2().rewrite(func)
        return func
