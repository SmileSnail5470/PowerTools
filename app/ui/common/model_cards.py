from app.ui.widgets.custom_card_group_widget import StyleCard
from app.ui.common.model_profiles import ModelPlacement, ModelProfile, iter_placements


def build_model_card(
    capability_key: str,
    profile: ModelProfile,
    placement: ModelPlacement | None = None,
    parent=None,
    translator=None,
) -> StyleCard:
    media = placement.media if placement is not None else None
    tab = placement.section if placement is not None else None
    presentation = profile.presentation_for(capability_key, media=media, tab=tab)
    tr = translator or (lambda text: text)
    badge = presentation.get("badge")
    card = StyleCard(
        presentation.get("color", "#e2e8f0"),
        tr(presentation.get("title", profile.model_name)),
        tr(presentation.get("description", "")),
        parent=parent,
        vertical_layout=True,
        badge=tr(badge) if badge else None,
        icon=presentation.get("icon"),
    )
    card.set_name(profile.model_name)
    tooltip = profile.tooltip(capability_key, media=media, tab=tab)
    if tooltip:
        card.setToolTip(tr(tooltip))
    return card


def build_model_cards(
    capability_key: str,
    parent=None,
    translator=None,
    media: str | None = None,
    tab: str | None = None,
    primary: bool | None = None,
    include_hidden: bool = False,
) -> list[StyleCard]:
    return [
        build_model_card(capability_key, profile, placement=placement, parent=parent, translator=translator)
        for profile, placement in iter_placements(capability_key, media=media, tab=tab, primary=primary, include_hidden=include_hidden)
    ]


def build_model_cards_with_placement(
    capability_key: str,
    parent=None,
    translator=None,
    media: str | None = None,
    tab: str | None = None,
    primary: bool | None = None,
    include_hidden: bool = False,
) -> list[tuple[StyleCard, ModelPlacement]]:
    return [
        (build_model_card(capability_key, profile, placement=placement, parent=parent, translator=translator), placement)
        for profile, placement in iter_placements(capability_key, media=media, tab=tab, primary=primary, include_hidden=include_hidden)
    ]
