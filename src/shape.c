#include "shape.h"

size_t mx_shape_depth(struct TensorShape *shape) {
	size_t shape_depth = 0;
	size_t *shape_ptr = shape->shape;
	while (*shape_ptr != 0 && shape_depth < MAX_SHAPE_DIMS) {
		shape_ptr++;
		shape_depth++;
	}

	return shape_depth;
}

size_t mx_shape_storage_size(struct TensorShape *shape) {
	size_t storage_size = 1;
	size_t shape_depth = mx_shape_depth(shape);
	for (size_t i = 0; i < shape_depth; i++) {
		storage_size *= shape->shape[i];
	}

	return storage_size;
}


int mx_are_shapes_equal(struct TensorShape *a, struct TensorShape *b) {
	size_t shape_depth = mx_shape_depth(a);
	if (shape_depth != mx_shape_depth(b)) {
		return 0;
	}

	for (size_t i = 0; i < shape_depth; i++) {
		if (a->shape[i] != b->shape[i]) {
			return 0;
		}
	}

	return 1;
}


