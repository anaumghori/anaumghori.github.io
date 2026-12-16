(function () {
  var root = document.documentElement;
  var body = document.body;

  /* Photo hover label */
  var photo = document.querySelector('.pf-photo-content');
  if (photo) {
    var tip = document.createElement('div');
    tip.className = 'pf-photo-tip';
    tip.textContent = 'say hii to gooper';
    tip.setAttribute('aria-hidden', 'true');
    document.body.appendChild(tip);
    photo.addEventListener('mouseenter', function () {
      tip.style.display = 'block';
    });
    photo.addEventListener('mousemove', function (e) {
      tip.style.left = (e.clientX + 28) + 'px';
      tip.style.top = (e.clientY + 50) + 'px';
    });
    photo.addEventListener('mouseleave', function () {
      tip.style.display = 'none';
    });
  }

  /* Theme toggle */
  var themeBtn = document.getElementById('pf-theme-toggle');

  function applyTheme(dark) {
    root.classList.toggle('dark', dark);
    body.classList.toggle('dark-mode', dark);
    if (themeBtn) {
      var label = dark ? 'Switch to light mode' : 'Switch to dark mode';
      themeBtn.setAttribute('aria-label', label);
      themeBtn.setAttribute('title', label);
    }
  }

  applyTheme(localStorage.getItem('theme') === 'dark');

  if (themeBtn) {
    themeBtn.addEventListener('click', function () {
      var dark = !root.classList.contains('dark');
      localStorage.setItem('theme', dark ? 'dark' : 'light');
      applyTheme(dark);
    });
  }

  /* Background color picker */
  var colorBtn = document.getElementById('pf-color-toggle');
  var palette = document.getElementById('pf-palette');
  var swatches = palette ? palette.querySelectorAll('.pf-swatch') : [];

  function markSelected() {
    var current = localStorage.getItem('pfWallpaper') || '';
    for (var i = 0; i < swatches.length; i++) {
      var c = swatches[i].getAttribute('data-color') || '';
      swatches[i].classList.toggle('selected', c === current);
    }
  }

  function setPaletteOpen(open) {
    if (!palette || !colorBtn) return;
    palette.classList.toggle('open', open);
    colorBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
  }

  markSelected();

  if (colorBtn && palette) {
    colorBtn.addEventListener('click', function (e) {
      e.stopPropagation();
      setPaletteOpen(!palette.classList.contains('open'));
    });

    palette.addEventListener('click', function (e) {
      e.stopPropagation();
    });

    for (var i = 0; i < swatches.length; i++) {
      swatches[i].addEventListener('click', function () {
        var color = this.getAttribute('data-color') || '';
        if (color) {
          root.style.setProperty('--pf-bg-custom', color);
          localStorage.setItem('pfWallpaper', color);
        } else {
          root.style.removeProperty('--pf-bg-custom');
          localStorage.removeItem('pfWallpaper');
        }
        markSelected();
        setPaletteOpen(false);
      });
    }

    document.addEventListener('click', function () {
      setPaletteOpen(false);
    });

    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape') {
        setPaletteOpen(false);
      }
    });
  }

  /* Projects carousel */
  var carouselTrack = document.getElementById('pf-cards-track');
  if (carouselTrack) {
    var carouselPrev = document.getElementById('pf-carousel-prev');
    var carouselNext = document.getElementById('pf-carousel-next');
    var carouselDots = document.getElementById('pf-carousel-dots');
    var carouselCards = carouselTrack.children;
    var carouselIndex = 0;

    var visibleCards = function () {
      var w = window.innerWidth;
      if (w <= 800) return 1;
      if (w <= 1024) return 2;
      return 3;
    };

    var maxCarouselIndex = function () {
      return Math.max(0, carouselCards.length - visibleCards());
    };

    var renderCarouselDots = function () {
      if (!carouselDots) return;
      var total = maxCarouselIndex() + 1;
      if (carouselDots.children.length !== total) {
        carouselDots.innerHTML = '';
        for (var d = 0; d < total; d += 1) {
          var dot = document.createElement('button');
          dot.type = 'button';
          dot.className = 'pf-dot';
          dot.setAttribute('aria-label', 'Go to projects position ' + (d + 1));
          (function (pos) {
            dot.addEventListener('click', function () {
              carouselIndex = pos;
              updateCarousel();
            });
          })(d);
          carouselDots.appendChild(dot);
        }
      }
      for (var k = 0; k < carouselDots.children.length; k += 1) {
        carouselDots.children[k].classList.toggle('active', k === carouselIndex);
      }
    };

    var updateCarousel = function () {
      if (visibleCards() === 1) {
        carouselTrack.style.transform = 'none';
        return;
      }
      var max = maxCarouselIndex();
      if (carouselIndex > max) carouselIndex = max;
      if (carouselIndex < 0) carouselIndex = 0;
      var offset = carouselCards.length ? carouselCards[carouselIndex].offsetLeft : 0;
      carouselTrack.style.transform = 'translateX(' + (-offset) + 'px)';
      if (carouselPrev) carouselPrev.disabled = carouselIndex === 0;
      if (carouselNext) carouselNext.disabled = carouselIndex === max;
      renderCarouselDots();
    };

    if (carouselPrev) {
      carouselPrev.addEventListener('click', function () {
        carouselIndex -= 1;
        updateCarousel();
      });
    }

    if (carouselNext) {
      carouselNext.addEventListener('click', function () {
        carouselIndex += 1;
        updateCarousel();
      });
    }

    window.addEventListener('resize', updateCarousel);
    window.addEventListener('load', updateCarousel);
    updateCarousel();
  }

  /* Typewriter title */
  var typeEl = document.getElementById('pf-typewriter');
  if (typeEl) {
    var fullText = typeEl.getAttribute('data-text') || typeEl.textContent;
    var reduceMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    if (!reduceMotion) {
      typeEl.textContent = '';
      var index = 0;
      var typeNext = function () {
        if (index < fullText.length) {
          index += 1;
          typeEl.textContent = fullText.slice(0, index);
          setTimeout(typeNext, 85);
        }
      };
      setTimeout(typeNext, 350);
    }
  }
})();
