"""SULFUR - user interface, split by area. Each module adds methods to App as a mixin;
all state lives on the App instance (see App.__init__ in sulfur/app.py)."""
import OpenGL

OpenGL.ERROR_CHECKING = False  # on purpose (speed); must be set before OpenGL.GL is imported
