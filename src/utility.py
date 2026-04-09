import tkinter as tk
import cv2
import numpy as np

def get_screen_resolution():
    root = tk.Tk()
    root.withdraw()  # Hide the main window
    width = root.winfo_screenwidth()
    height = root.winfo_screenheight()
    return width, height
