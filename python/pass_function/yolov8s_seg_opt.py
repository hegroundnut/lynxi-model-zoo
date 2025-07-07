from pass_function.common_pass import *

__all__ = [
    "InceptionV4DelTransform",
]
@function_pass(opt_level=1, required=["InferType"])
class InceptionV4DelTransform:#InceptionV4
    def __init__(self):
        pass

    @do_runing(lambda:True)
    def transform_function(self, func, mod, ctx):
        func = relay.Function(func.params, func.body, None, func.type_params, func.attrs)
        class DelTransform(relay.dataflow_pattern.DFPatternCallback):
            def __init__(self):
                super(DelTransform, self).__init__()
                self.input = wildcard()
                self.mul_const = is_constant()

                # Graph
                self.trans = is_op("layout_transform")(self.input)
                self.mul = is_op("multiply")(self.trans, self.mul_const)
                self.cast = is_op("lyn_cast2")(self.mul)
                self.pattern = is_op("layout_transform")(self.cast)

            def callback(self, pre, post, node_map):
                input = node_map[self.input][0]
                trans1 = node_map[self.trans][0]
                trans2 = node_map[self.pattern][0]
                mul_const = node_map[self.mul_const][0]

                if trans1.attrs['src_layout'] != 'NHWC' and trans1.attrs['dst_layout'] != 'NCHW':
                    return post
                if trans2.attrs['src_layout'] != 'NCHW' and trans2.attrs['dst_layout'] != 'NHWC':
                    return post

                w_shape = infer_shape(mul_const)
                if len(w_shape) != 1:
                    return post
                mul_const = mul_const.data.asnumpy().reshape(-1)
                mul_const = relay.const(mul_const[0])
                new_mul = relay.multiply(input, mul_const)
                import lyngor as lyn
                dtype = node_map[self.cast][0].attrs['dtype']
                new_call = lyn.apu.cast2(new_mul, dtype)
                return new_call

        func = DelTransform().rewrite(func)
        return func
