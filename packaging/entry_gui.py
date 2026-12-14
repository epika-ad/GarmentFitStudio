# GarmentFitStudio.exe: the app. freeze_support first: the job and reader processes start this same exe.
import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from garmentfit.app.main import main
    sys.exit(main())
