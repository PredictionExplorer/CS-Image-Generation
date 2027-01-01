// The film kernel encodes the prints with a power of 1/2.2 and Rec. 709
// primaries. Describe those samples directly, without another tone curve.
#include <lcms2.h>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace {
void check(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
void label(cmsHPROFILE p, cmsTagSignature tag, const char* text) {
    auto m = cmsMLUalloc(nullptr, 1);
    check(m != nullptr, "Cannot allocate ICC text");
    check(cmsMLUsetASCII(m, "en", "US", text) && cmsWriteTag(p, tag, m), "Cannot write ICC label");
    cmsMLUfree(m);
}
} // namespace
int main(int argc, char** argv) try {
    check(argc == 2, "Expected a profile path");
    const cmsCIExyY white = {.3127, .3290, 1.};
    const cmsCIExyYTRIPLE primaries = {{.640, .330, 1.}, {.300, .600, 1.}, {.150, .060, 1.}};
    auto gamma = cmsBuildGamma(nullptr, 2.2);
    check(gamma != nullptr, "Cannot create transfer function");
    cmsToneCurve* curves[3] = {gamma, gamma, gamma};
    auto p = cmsCreateRGBProfile(&white, &primaries, curves);
    cmsFreeToneCurve(gamma);
    check(p != nullptr, "Cannot create RGB profile");
    cmsSetProfileVersion(p, 4.3);
    label(p, cmsSigProfileDescriptionTag, "Gravity RGB D65 Gamma 2.2");
    label(p, cmsSigCopyrightTag, "Generated with Little CMS");
    check(cmsSaveProfileToFile(p, argv[1]), "Cannot save profile");
    cmsCloseProfile(p);
    auto q = cmsOpenProfileFromFile(argv[1], "r");
    check(q && cmsGetColorSpace(q) == cmsSigRgbData, "Invalid saved profile");
    for (auto tag : {cmsSigRedTRCTag, cmsSigGreenTRCTag, cmsSigBlueTRCTag}) {
        auto curve = static_cast<cmsToneCurve*>(cmsReadTag(q, tag));
        check(curve && std::abs(cmsEvalToneCurveFloat(curve, .5f) - std::pow(.5, 2.2)) < .00001,
              "Incorrect saved transfer function");
    }
    cmsCloseProfile(q);
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "Colour: %s\n", e.what());
    return 1;
}
