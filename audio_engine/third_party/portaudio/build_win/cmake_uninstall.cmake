if(NOT EXISTS "C:/Users/harsh/OneDrive/Desktop/Real-Time Edge Audio Denoising Engine/audio_engine/third_party/portaudio/build_win/install_manifest.txt")
  message(FATAL_ERROR "Cannot find install manifest: C:/Users/harsh/OneDrive/Desktop/Real-Time Edge Audio Denoising Engine/audio_engine/third_party/portaudio/build_win/install_manifest.txt")
endif(NOT EXISTS "C:/Users/harsh/OneDrive/Desktop/Real-Time Edge Audio Denoising Engine/audio_engine/third_party/portaudio/build_win/install_manifest.txt")

file(READ "C:/Users/harsh/OneDrive/Desktop/Real-Time Edge Audio Denoising Engine/audio_engine/third_party/portaudio/build_win/install_manifest.txt" files)
string(REGEX REPLACE "\n" ";" files "${files}")
foreach(file ${files})
  message(STATUS "Uninstalling $ENV{DESTDIR}${file}")
  if(IS_SYMLINK "$ENV{DESTDIR}${file}" OR EXISTS "$ENV{DESTDIR}${file}")
    exec_program(
      "C:/Users/harsh/AppData/Local/Programs/Python/Python310/Lib/site-packages/cmake/data/bin/cmake.exe" ARGS "-E remove \"$ENV{DESTDIR}${file}\""
      OUTPUT_VARIABLE rm_out
      RETURN_VALUE rm_retval
      )
    if(NOT "${rm_retval}" STREQUAL 0)
      message(FATAL_ERROR "Problem when removing $ENV{DESTDIR}${file}")
    endif(NOT "${rm_retval}" STREQUAL 0)
  else(IS_SYMLINK "$ENV{DESTDIR}${file}" OR EXISTS "$ENV{DESTDIR}${file}")
    message(STATUS "File $ENV{DESTDIR}${file} does not exist.")
  endif(IS_SYMLINK "$ENV{DESTDIR}${file}" OR EXISTS "$ENV{DESTDIR}${file}")
endforeach(file)
