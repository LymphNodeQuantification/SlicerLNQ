#-----------------------------------------------------------------------------
set(MODULE_NAME LNQTrainer)

#-----------------------------------------------------------------------------
set(MODULE_PYTHON_SCRIPTS
  ${MODULE_NAME}.py
  ${MODULE_NAME}Lib/__init__.py
  ${MODULE_NAME}Lib/charts.py
  ${MODULE_NAME}Lib/link.py
  ${MODULE_NAME}Lib/paint.py
  ${MODULE_NAME}Lib/view.py
  )

# The module imports the wire format, the client and the candidate growth from the server
# package, so the two can never disagree. Only those pure-Python files are installed with the
# module; the rest of server/ is copied to a GPU host, not into Slicer.
set(MODULE_PYTHON_RESOURCES
  Resources/Icons/${MODULE_NAME}.png
  Resources/js/echarts.min.js
  server/lnq_trainer_server/__init__.py
  server/lnq_trainer_server/codec.py
  server/lnq_trainer_server/client.py
  server/lnq_trainer_server/candidates.py
  server/lnq_trainer_server/labels.py
  )

#-----------------------------------------------------------------------------
slicerMacroBuildScriptedModule(
  NAME ${MODULE_NAME}
  SCRIPTS ${MODULE_PYTHON_SCRIPTS}
  RESOURCES ${MODULE_PYTHON_RESOURCES}
  WITH_GENERIC_TESTS
  )

#-----------------------------------------------------------------------------
if(BUILD_TESTING)
  add_subdirectory(Testing)
endif()
