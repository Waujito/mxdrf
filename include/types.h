#ifndef TYPES_H
#define TYPES_H

#include <stdio.h>
#include <errno.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef float mx_float32_t;

#ifndef _Nullable
#define _Nullable
#endif

// ======================================================
// Error handling
// ======================================================
enum MXError {
	MXS_OK = 0,
	MXS_FAILURE,
	MXS_ALLOCATION,
	MXS_DTYPE_MISMATCH,
	MXS_SHAPE_MISMATCH
};

typedef unsigned int MXError_t;

#define MX_DEBUG
#if defined (NDEBUG) && defined (MX_DEBUG)
#undef MX_DEBUG
#endif

#define MX_FAILED(status)		((status) != MXS_OK)
#define MX_SUCCEEDED(status)		((status) == MXS_OK)

#define MX_EXIT_POINT	exit
#define	MX_FAIL(status)	{ ret = status; goto exit; } (void)0	
#define	MX_FAIL_IMPL(status) MX_FAIL(MXS_OK)
#define MX_CHECKED(cmd)	{ if (MX_FAILED(ret = (cmd))) goto exit; } (void)0
#define MX_FAIL_NONZERO(cmd)	{ if (cmd) MX_FAIL_IMPL(); } (void)0

#define eprintf(...) fprintf(stderr, __VA_ARGS__)

#define MX_STRINGIZING(x)	#x
#define MX_STR(x)		MX_STRINGIZING(x)
#define MX_FILE_LINE		__FILE__ ":" MX_STR(__LINE__)
#define MX_FUNC_NAME		__func__

#define log_error(fmt, ...)						\
	eprintf("An error captured in " MX_FILE_LINE			\
	": " fmt "\n", ##__VA_ARGS__)

#define log_perror(fmt, ...)						\
	log_error(fmt ": %s", ##__VA_ARGS__, strerror(errno))

#ifdef _DEBUG
	#define log_debug(...) eprintf(__VA_ARGS__)
#else /* _DEBUG */
	#define log_debug(...) (void)0
#endif /* _DEBUG */

#define mx_close(fd)	if ((fd) >= 0) close(fd)
#define mx_fclose(file)	if ((file)) fclose(file)

// ======================================================
// Debug symbols
// ======================================================

struct mx_debug {
	/* nullable */
	const char *var_name;

	/* nullable */
	void *var_ptr;

	/* nullable */
	const char *filename;

	/* if null = 0 */
	int line;

	/* nullable */
	const char *func_name;
};

#define GET_MX_DEBUG(varName)						\
	((struct mx_debug) {						\
		.var_name	= #varName,				\
		.var_ptr	= &varName,				\
		.filename	= __FILE__,				\
		.line		= __LINE__,				\
		.func_name	= MX_FUNC_NAME				\
	})

#define FPRINT_MX_DEBUG(stream, ds_debug, line_pref)			\
	fprintf(stream,							\
		line_pref "Created as &(%s) = [%p]\n"			\
		line_pref "Created at %s:%d:%s()\n",			\
		(ds_debug).var_name, (ds_debug).var_ptr,		\
		(ds_debug).filename, (ds_debug).line,			\
		(ds_debug).func_name					\
	)

#define MX_DUMP_CALLEE_REPORT(stream)					\
	fprintf(stream, "MXDRF Dump called at\n");		\
	fprintf(stream, "%s:%d:%s()\n", __FILE__, __LINE__,		\
			MX_FUNC_NAME);

#ifdef __cplusplus
}
#endif

#endif /* TYPES_H */
