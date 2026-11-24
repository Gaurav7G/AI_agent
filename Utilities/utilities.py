import os

START_SEQUENCE = "\033[90m"  #ANSI escape sequence to set the color to bright black (gray) 
END_SEQUENCE = "\033[0m"  #ANSI escape sequence to reset the color back to default

def log(text):
    if(os.getenv("DEBUG") == "TRUE"):
        print(f"     {START_SEQUENCE}{text}{END_SEQUENCE}")  #Print the log message in gray color