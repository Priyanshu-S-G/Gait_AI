Gait Guard AI - Biomechanics Reference module

1. Copy biomechanics_page.py into your existing prototype/biomechanics/ folder.
2. Keep normal_gait_joint_angles.csv in prototype/biomechanics/outputs/.
3. In the existing app.py, add a page selector in the sidebar and call render_biomechanics_page() when selected.

Example integration (adapt to your existing sidebar; do not replace your existing app):

from biomechanics.biomechanics_page import render_biomechanics_page

page = st.sidebar.radio("Prototype module", ["FoG Detection", "Biomechanics Reference"])
if page == "Biomechanics Reference":
    render_biomechanics_page()
    st.stop()

Put that page-selection block before the existing FoG dashboard content. The existing app can remain the default FoG Detection page.

The page reads its CSV relative to its own file location, so it does not depend on the terminal working directory.
