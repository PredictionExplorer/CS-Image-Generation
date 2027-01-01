#pragma once
// Shared by the native camera and Metal. No lighting parameter changes a mass.
namespace atelier {
enum Look : unsigned {
    Untreated,
    Filigree,
    Lacquer,
    Opal,
    Calligraphy,
    Corona,
    Nocturne,
    Solstice,
    Flight,
    Procession,
    Adagio,
    Daybreak,
    GoldDust,
    Stardust,
    Aureole,
    Umbra,
    Kindling,
    Inscription,
    Atlas,
    Quill,
    Halo,
    Gilt,
    Relief,
    Diptych,
    Reverie,
    Prominence,
    Chiaroscuro,
    Palimpsest,
    Duet,
    Orrery,
    Vesper,
    Verdigris,
    Tenebrae,
    LookCount,
    Folio
};
inline bool vesper(Look look) {
    return look == Folio || look == Vesper || look == Verdigris || look == Tenebrae;
}
inline bool paired(Look look) {
    return look == Diptych || look == Reverie || look == Prominence || look == Chiaroscuro ||
           look == Palimpsest || look == Duet || look == Orrery || vesper(look);
}
inline bool twoBody(Look look) {
    return look == Duet || look == Orrery || vesper(look);
}
inline bool returning(Look look) {
    return look == Halo || paired(look);
}
inline bool designed(Look look) {
    return look == Gilt || returning(look) || look == Relief;
}
inline bool engraving(Look look) {
    return look == Inscription || look == Atlas || look == Quill || look == Gilt || look == Reverie ||
           look == Palimpsest || vesper(look);
}
inline bool attenuateDust(Look look) {
    return look == Aureole || look == Umbra || look == Kindling || engraving(look) || designed(look);
}
inline bool withDust(Look look) {
    return look == GoldDust || look == Stardust || attenuateDust(look);
}
inline bool allTime(Look look) {
    return look == Atlas || look == Quill;
}
inline bool closeStudy(Look look) {
    return look == Daybreak || (withDust(look) && !allTime(look));
}
inline bool singleTake(Look look) {
    return closeStudy(look) || allTime(look) || look == Adagio || look == Flight || look == Procession;
}
inline bool selective(Look look) {
    return singleTake(look) || look == Corona || look == Solstice || look == Nocturne;
}
enum { InkSegments = 25000 };

struct Style {
    Look look;
    float filmTime; // the travelling key light follows presentation time
    float focus;    // strength of the selected encounter
    unsigned signature;
};
} // namespace atelier
