#ifndef MX_TENSOR_H
#define MX_TENSOR_H

#include "types.h"
#include "shape.h"

#ifdef __cplusplus
extern "C" {
#endif

enum MXDtype {
	MXDTYPE_FLOAT32,
};

struct tensor;
struct TensorGrad;

struct GradFn {
	MXError_t(*prop_fn)(struct TensorGrad *_Nullable grad_data);

	const char *name;
};

struct TensorGrad {
	int requires_grad;
	struct Tensor *grad_tensor;

	const struct GradFn *grad_fn;
	struct Tensor *self_tensor;

	/**
	 * Array, not a single tensor pointer
	 */
	struct Tensor **input_tensors;
	size_t input_cnt;
};

struct Tensor {
	struct TensorGrad grad;
	struct Tensor *prev_tensor;

	int linked_ct;

	enum MXDtype dtype;

	struct TensorShape shape;

	void *data;
};

MXError_t tensor_ctor(struct Tensor **dst, enum MXDtype dtype, struct TensorShape shape);
void tensor_dtor(struct Tensor *tensor);
void tensor_print(struct Tensor *tensor, FILE *stream);
MXError_t tensor_require_grad(struct Tensor *tensor);
MXError_t tensor_fill_zeros(struct Tensor *tensor);
MXError_t tensor_fill_ones(struct Tensor *tensor);
MXError_t tensor_zero_grad(struct Tensor *tensor);
MXError_t tensor_backward(struct Tensor *tensor);

#ifdef __cplusplus
}
#endif

#endif /* MX_TENSOR_H */
