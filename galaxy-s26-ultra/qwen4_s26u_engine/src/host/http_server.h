#ifndef HTTP_SERVER_H
#define HTTP_SERVER_H

#include "qwen4_engine.h"

#ifdef __cplusplus
extern "C" {
#endif

int qw4_serve_http(Qw4Engine *e, const char *bind_host, int port);

#ifdef __cplusplus
}
#endif

#endif /* HTTP_SERVER_H */
