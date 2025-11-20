#include "tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

MXError_t tensor_add_operator(struct Tensor **result, struct Tensor *a, struct Tensor *b);
MXError_t tensor_mul_operator(struct Tensor **result, struct Tensor *a, struct Tensor *b);

#ifdef __cplusplus
}
#endif
