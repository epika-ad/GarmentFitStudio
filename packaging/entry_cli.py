# gfit.exe: the command line.
import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from garmentfit.gfit import main
    sys.exit(main())
