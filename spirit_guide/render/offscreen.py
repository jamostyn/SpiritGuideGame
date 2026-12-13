"""Keeps picture-only runs invisible on macOS: no Dock icon, never the front app."""

import ctypes
import ctypes.util
import sys

PROHIBITED = 2  # macOS activation policy: the process may not appear in the Dock or come to the front


def _application():
    """(message sender, the shared NSApplication, selector maker) through the Objective-C runtime."""
    objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
    ctypes.cdll.LoadLibrary(ctypes.util.find_library("AppKit"))
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.sel_registerName.restype = ctypes.c_void_p
    send = objc.objc_msgSend
    send.restype, send.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_void_p]
    app = send(objc.objc_getClass(b"NSApplication"), objc.sel_registerName(b"sharedApplication"))
    return send, app, objc.sel_registerName


def stay_off_screen():
    """Call before the graphics start. Without it, even a windowless run shows Python in the Dock."""
    if sys.platform != "darwin":
        return
    try:
        send, app, selector = _application()
        send.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long]
        send(app, selector(b"setActivationPolicy:"), PROHIBITED)
    except (OSError, AttributeError) as error:
        # Pictures still work without this; say so rather than fail the run.
        print(f"Could not hide this run from the Dock ({error}); it may show a Python icon.", file=sys.stderr)


def activation_policy():
    """The current macOS activation policy number (None off macOS). For checking stay_off_screen worked."""
    if sys.platform != "darwin":
        return None
    send, app, selector = _application()
    send.restype, send.argtypes = ctypes.c_long, [ctypes.c_void_p, ctypes.c_void_p]
    return send(app, selector(b"activationPolicy"))
