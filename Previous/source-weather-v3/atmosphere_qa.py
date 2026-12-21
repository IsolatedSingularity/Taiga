"""Compatibility entry point for the current atmosphere verification."""
import runpy
if __name__ == '__main__':
    runpy.run_module('render_checks', run_name='__main__')
