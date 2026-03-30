(function () {
    const sidebar = document.getElementById("sidebar");
    const menuBtn = document.getElementById("mobileMenuBtn");
    const backdrop = document.getElementById("sidebarBackdrop");

    if (!sidebar) {
        return;
    }

    function isMobile() {
        return window.matchMedia("(max-width: 991.98px)").matches;
    }

    function openSidebar() {
        sidebar.classList.add("show");
        if (backdrop) backdrop.classList.add("show");
    }

    function closeSidebar() {
        sidebar.classList.remove("show");
        if (backdrop) backdrop.classList.remove("show");
    }

    function toggleSidebar() {
        if (!isMobile()) {
            sidebar.classList.toggle("collapsed");
            return;
        }

        if (sidebar.classList.contains("show")) {
            closeSidebar();
        } else {
            openSidebar();
        }
    }

    window.toggleSidebar = toggleSidebar;

    if (menuBtn) {
        menuBtn.addEventListener("click", toggleSidebar);
    }

    if (backdrop) {
        backdrop.addEventListener("click", closeSidebar);
    }

    sidebar.querySelectorAll("a.menu-item").forEach((item) => {
        item.addEventListener("click", () => {
            if (isMobile()) closeSidebar();
        });
    });

    window.addEventListener(
        "scroll",
        () => {
            if (isMobile() && sidebar.classList.contains("show")) {
                closeSidebar();
            }
        },
        { passive: true }
    );

    window.addEventListener("resize", () => {
        if (!isMobile()) {
            closeSidebar();
        }
    });
})();
