from pass_function.common_pass import *

__all__ = [
    "SliceAddSliceRewrite",
    "SliceToSpacetodepth",
]

@function_pass(opt_level=1, required=["InferType"])
class SliceAddSliceRewrite:
    @do_runing(lambda:True)
    def transform_function(self, func, mod, ctx):
        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)

        class SliceAddSliceRewriteMutator(tvm.relay.ExprMutator):

            def slice_axis(self, call):
                input_shape = relay.frontend.common.infer_shape(call.args[0])
                begin = [i.value for i in call.attrs['begin']]
                begin_change_axis = [i for i in range(len(begin)) if begin[i] != 0]
                end = [i.value for i in call.attrs['end']]
                end_change_axis = [i for i in range(len(end)) if end[i] != input_shape[i]]
                strides = [i.value for i in call.attrs['strides']]
                strides_change_axis = [i for i in range(len(strides)) if strides[i] != 1]
                change_axis = list(set(begin_change_axis + end_change_axis + strides_change_axis))
                return change_axis

            def strided_slice_axis(self, call):
                strides = [i.value for i in call.attrs['strides']]
                strides_axis = [i for i in range(len(strides)) if strides[i] != 1]
                return strides_axis

            def visit_call(self, call):
                if call.op == tvm.relay.op.get("strided_slice"):
                    if isinstance(call.args[0], tvm.relay.expr.Call) and call.args[0].op == tvm.relay.op.get("strided_slice"):
                        first_change_axis = self.slice_axis(call)
                        first_strided_axis = self.strided_slice_axis(call)
                        second_change_axis = self.slice_axis(call.args[0])
                        second_strided_axis = self.strided_slice_axis(call.args[0])
                        # TODO: support slice in different axis merge to one slice
                        if (first_change_axis == first_strided_axis) and (second_change_axis == second_strided_axis
                            ) and (first_strided_axis != second_strided_axis):
                            input_shape = relay.frontend.common.infer_shape(call.args[0].args[0])
                            begin = [0] * len(input_shape)
                            end = list(input_shape)
                            strides = [1] * len(input_shape)

                            for axis in second_strided_axis:
                                begin[axis] = call.args[0].attrs["begin"][axis].value
                                end[axis] = call.args[0].attrs["end"][axis].value
                                strides[axis] = call.args[0].attrs["strides"][axis].value
                            for axis in first_strided_axis:
                                begin[axis] = call.attrs["begin"][axis].value
                                end[axis] = call.attrs["end"][axis].value
                                strides[axis] = call.attrs["strides"][axis].value
                            out = relay.strided_slice(call.args[0].args[0], begin, end, strides)
                            return self.visit(out)
                new_fn = self.visit(call.op)
                new_args = [self.visit(arg) for arg in call.args]
                return tvm.relay.Call(new_fn, new_args, call.attrs)
        return SliceAddSliceRewriteMutator().visit(func)


@function_pass(opt_level=1, required=["InferType"])
class SliceToSpacetodepth:

    @do_runing(lambda:True)
    def transform_function(self, func, mod, ctx):
        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)

        class SliceToSpacetodepth(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):

                super(SliceToSpacetodepth, self).__init__()
                self.input_0 = wildcard()
                self.input_1 = is_op('strided_slice')(self.input_0, is_constant(), is_constant(), is_constant())
                self.input_2 = is_op('strided_slice')(self.input_0, is_constant(), is_constant(), is_constant())
                self.input_3 = is_op('strided_slice')(self.input_0, is_constant(), is_constant(), is_constant())
                self.input_4 = is_op('strided_slice')(self.input_0, is_constant(), is_constant(), is_constant())
                self.inputs = is_tuple([self.input_1, self.input_2, self.input_3, self.input_4])
                self.pattern = is_op('concatenate')(self.inputs)

            def get_stride(self, call):
                return tuple([i.value for i in call.attrs['strides']])

            def get_end(self, call):
                return tuple([i.value for i in call.attrs['end']])

            def get_begin(self, call, layout):
                begin = tuple([i.value for i in call.attrs['begin']])
                return (begin[layout.find("H")], begin[layout.find("W")])

            def gen_weight(self, slice_begin, in_channel):
                slice_list = [(0,0), (0,1), (1,0), (1,1)]
                weight_list = [(1,0,0,0), (0,1,0,0), (0,0,1,0), (0,0,0,1)]
                weight_oi = np.eye(in_channel).reshape([in_channel, in_channel, 1, 1])
                weight_hw = np.array(weight_list[slice_list.index(slice_begin)]).reshape([2,2])
                weight = weight_oi * weight_hw
                return weight

            def callback(self, pre, post, node_map):
                shape = relay.frontend.common.infer_shape(pre.args[0][0].args[0])
                if len(set([self.get_stride(pre.args[0][0]), self.get_stride(pre.args[0][1]),
                        self.get_stride(pre.args[0][2]), self.get_stride(pre.args[0][3])])) != 1:
                    return post
                elif len(set([self.get_end(pre.args[0][0]), self.get_end(pre.args[0][1]),
                        self.get_end(pre.args[0][2]), self.get_end(pre.args[0][3])])) != 1:
                    return post
                elif len(shape) != 4:
                    return post
                elif self.get_stride(pre.args[0][0]).count(2) > 2:
                    return post
                strides = self.get_stride(pre.args[0][0])
                if strides[2] == strides[3] == 2:
                    layout = "NCHW"
                elif strides[1] == strides[2] == 2:
                    layout = "NHWC"
                else:
                    return post

                if (self.get_begin(pre.args[0][0], layout), self.get_begin(pre.args[0][1], layout), self.get_begin(pre.args[0][2], layout),
                    self.get_begin(pre.args[0][3], layout)) == ((0,0), (0,1), (1,0), (1,1)):
                    data = pre.args[0][0].args[0] if layout == "NHWC" else relay.layout_transform(pre.args[0][0].args[0], "NCHW", "NHWC")
                    tmp_out = relay.nn.space_to_depth(data, 2, "NHWC")
                    return tmp_out if layout == "NHWC" else relay.layout_transform(tmp_out, "NHWC", "NCHW")
                elif set([self.get_begin(pre.args[0][0], layout), self.get_begin(pre.args[0][1], layout), self.get_begin(pre.args[0][2], layout),
                    self.get_begin(pre.args[0][3], layout)]) == set([(0,0), (1,0), (0,1), (1,1)]):
                    weight_1 = self.gen_weight(self.get_begin(pre.args[0][0], layout), shape[layout.find("C")])
                    weight_2 = self.gen_weight(self.get_begin(pre.args[0][1], layout), shape[layout.find("C")])
                    weight_3 = self.gen_weight(self.get_begin(pre.args[0][2], layout), shape[layout.find("C")])
                    weight_4 = self.gen_weight(self.get_begin(pre.args[0][3], layout), shape[layout.find("C")])
                    weight = np.concatenate([weight_1, weight_2, weight_3, weight_4], axis=0).astype("float32")
                    weight = relay.const(weight)
                    out = relay.nn.conv2d(pre.args[0][0].args[0], weight, (2,2), data_layout=layout)
                    return out
                else:
                    return post
        return SliceToSpacetodepth().rewrite(func)