/* Load embedded CPython in the app process so AppKit receives open-document events.
   Give Python its bundled executable path for ordinary -m and script subprocesses. */
#include <CoreFoundation/CoreFoundation.h>
#include <dlfcn.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    char resources[PATH_MAX];
    CFURLRef url = CFBundleCopyResourcesDirectoryURL(CFBundleGetMainBundle());
    if (!url || !CFURLGetFileSystemRepresentation(url, true, (UInt8 *)resources, sizeof resources))
        return 1;
    CFRelease(url);
    char *python, *library, *startup;
    if (asprintf(&python, "%s/python/bin/python3.10", resources) < 0 ||
        asprintf(&library, "%s/python/lib/libpython3.10.dylib", resources) < 0 ||
        asprintf(&startup, "%s/quill/desktop/packaging/start.py", resources) < 0)
        return 1;
    void *handle = dlopen(library, RTLD_NOW | RTLD_GLOBAL);
    if (!handle) { fprintf(stderr, "%s\n", dlerror()); return 1; }
    int (*run)(int, char **) = dlsym(handle, "Py_BytesMain");
    if (!run) return 1;
    char **args = calloc(argc + 4, sizeof(*args));
    if (!args) return 1;
    args[0] = python;
    args[1] = "-I";
    args[2] = "-B";
    args[3] = startup;
    for (int i = 1; i < argc; i++) args[i + 3] = argv[i];
    return run(argc + 3, args);
}
