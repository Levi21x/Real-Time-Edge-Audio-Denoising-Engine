#pragma once
/*
 * ort_sal_compat.h
 * ----------------
 * MinGW / GCC compatibility shim for ONNX Runtime C API.
 *
 * ONNX Runtime uses SAL2 annotations (MSVC-specific). The ORT header guards
 * them with  #ifndef _WIN32 — but MinGW defines _WIN32 on Windows, so the
 * system sal.h gets pulled in. MinGW's sal.h is incomplete and causes parse
 * errors with GCC. This shim forces all SAL macros to empty before the ORT
 * header is included.
 */

#if defined(__GNUC__) && !defined(_MSC_VER)
// Prevent system sal.h from doing anything
#  ifndef _SAL_H_INCLUDED
#    define _SAL_H_INCLUDED
#  endif
#  ifndef SAL_H
#    define SAL_H
#  endif
// Force ORT's own #ifndef _WIN32 guard to trigger by temporarily undefining
// _WIN32 around this header. We can't do that directly, so instead we define
// every SAL annotation that ORT uses as empty:
#  ifndef _In_
#    define _In_
#  endif
#  ifndef _In_z_
#    define _In_z_
#  endif
#  ifndef _In_opt_
#    define _In_opt_
#  endif
#  ifndef _In_opt_z_
#    define _In_opt_z_
#  endif
#  ifndef _Out_
#    define _Out_
#  endif
#  ifndef _Outptr_
#    define _Outptr_
#  endif
#  ifndef _Out_opt_
#    define _Out_opt_
#  endif
#  ifndef _Inout_
#    define _Inout_
#  endif
#  ifndef _Inout_opt_
#    define _Inout_opt_
#  endif
#  ifndef _Frees_ptr_opt_
#    define _Frees_ptr_opt_
#  endif
#  ifndef _Ret_maybenull_
#    define _Ret_maybenull_
#  endif
#  ifndef _Ret_notnull_
#    define _Ret_notnull_
#  endif
#  ifndef _Check_return_
#    define _Check_return_
#  endif
#  ifndef _Outptr_result_maybenull_
#    define _Outptr_result_maybenull_
#  endif
#  ifndef _In_reads_
#    define _In_reads_(n)
#  endif
#  ifndef _In_reads_bytes_
#    define _In_reads_bytes_(n)
#  endif
#  ifndef _Out_writes_
#    define _Out_writes_(n)
#  endif
#  ifndef _Out_writes_bytes_
#    define _Out_writes_bytes_(n)
#  endif
#  ifndef _Out_writes_bytes_to_opt_
#    define _Out_writes_bytes_to_opt_(n, k)
#  endif
#  ifndef _Outptr_result_buffer_maybenull_
#    define _Outptr_result_buffer_maybenull_(n)
#  endif
#  ifndef _In_NLS_string_
#    define _In_NLS_string_(n)
#  endif
#  ifndef _Post_readable_size_
#    define _Post_readable_size_(n)
#  endif
#  ifndef _Inout_updates_bytes_
#    define _Inout_updates_bytes_(n)
#  endif
#endif  // __GNUC__ && !_MSC_VER

#include <onnxruntime_cxx_api.h>
