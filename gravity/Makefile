# Gravity's release uses Mesa llvmpipe and software video encoders only.
# Run inside the isolated build or worker unit. See README.md.
ifeq ($(origin CXX),default)
CXX := clang++-18
endif
export CXX
CPPFLAGS := -Iserver -I.tools/deb/usr/include
CXXFLAGS := -O3 -std=c++20 -march=native -Wall -Wextra -Werror
LDLIBS := -pthread -l:libOpenGL.so.0 -l:libEGL.so.1
W := output/work
F := $(W)/folio
A := $(W)/atelier
S := $(W)/server
HEADERS := $(wildcard *.h atelier/*.h gold/*.h mesh/*.h folio/*.h server/*.h) server/simd/simd.h
SHADERS := $(wildcard *.metal folio/*.metal mesh/*.metal atelier/*.metal gold/*.metal)
.PHONY: all check check-recordings check-projection
all: $(W)/gravity $(S)/glsl.stamp $(A)/particles $(A)/Gravity.icc $(F)/photographer $(F)/light-meter $(F)/transit-geometry $(F)/long-measure
check: all $(S)/probe $(F)/camera-tests
	$(S)/probe
	$(F)/camera-tests
	python3 -m unittest discover -s folio
check-projection: all
	PYTHONPATH=folio python3 server/check-projection.py
check-recordings: check $(F)/stroke-tests $(F)/transit-tests
	$(F)/stroke-tests
	$(F)/transit-tests
$(A) $(S) $(F):
	mkdir -p $@
$(S)/glsl.stamp: server/shaders.py server/metal_stdlib server/section.comp $(SHADERS) $(HEADERS) | $(S)
	python3 server/shaders.py
	cp server/section.comp $(S)/glsl/section.comp
	touch $@
$(W)/gravity: server/Gravity.cpp $(HEADERS) | $(S)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LDLIBS) -o $@.part
	mv $@.part $@
$(S)/probe: server/probe.cpp $(HEADERS) | $(S)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LDLIBS) -o $@
$(A)/Gravity.icc: $(A)/profile
	$< $@
$(A)/profile: atelier/Profile.cpp | $(A)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -DCMS_NO_REGISTER_KEYWORD $< -l:liblcms2.so.2 -o $@
$(A)/particles: atelier/Particles.cpp $(HEADERS) | $(A)
$(F)/photographer: folio/Photographer.cpp $(HEADERS) | $(F)
$(F)/light-meter: folio/LightMeter.cpp | $(F)
$(F)/transit-geometry: folio/Movement.cpp $(HEADERS) | $(F)
$(F)/long-measure: folio/TimeMeasure.cpp | $(F)
$(F)/camera-tests: folio/PhotographTests.cpp $(HEADERS) | $(F)
$(F)/stroke-tests: folio/StrokeTests.cpp $(HEADERS) | $(F)
$(F)/transit-tests: folio/TransitTests.cpp $(HEADERS) | $(F)
$(F)/photographer $(F)/light-meter: CXXFLAGS += -ffp-contract=off
$(A)/particles $(F)/photographer $(F)/light-meter $(F)/transit-geometry $(F)/long-measure $(F)/camera-tests $(F)/stroke-tests $(F)/transit-tests:
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -o $@
