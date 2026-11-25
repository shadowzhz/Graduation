#[inline(always)]
fn bgr_to_hsv_opencv(b: u8, g: u8, r: u8) -> (u8, u8, u8) {
    let bi = b as i32;
    let gi = g as i32;
    let ri = r as i32;

    let vmax = bi.max(gi).max(ri);
    let vmin = bi.min(gi).min(ri);
    let diff = vmax - vmin;

    if diff == 0 {
        return (0, 0, vmax as u8);
    }

    let s = ((diff * 255 + (vmax >> 1)) / vmax) as u8;

    let (base, delta) = if vmax == ri {
        (0, gi - bi)
    } else if vmax == gi {
        (60, bi - ri)
    } else {
        (120, ri - gi)
    };

    let mut h = base
        + if delta >= 0 {
            (30 * delta + (diff >> 1)) / diff
        } else {
            -((-30 * delta + (diff >> 1)) / diff)
        };

    if h < 0 {
        h += 180;
    } else if h >= 180 {
        h -= 180;
    }

    (h as u8, s, vmax as u8)
}

#[no_mangle]
pub unsafe extern "C" fn ah_fused_hsv_threshold(
    img_ptr: *const u8,
    img_h: usize,
    img_w: usize,
    channels: usize,
    img_row_stride: isize,
    img_col_stride: isize,
    img_ch_stride: isize,
    mask_ptr: *mut u8,
    out_h: usize,
    out_w: usize,
    mask_row_stride: isize,
    mask_col_stride: isize,
    lh: u8,
    ls: u8,
    lv: u8,
    uh: u8,
    us: u8,
    uv: u8,
    step: usize,
) -> i32 {
    if step == 0 || (channels != 3 && channels != 4) {
        return -1;
    }
    if out_h == 0 || out_w == 0 || img_h == 0 || img_w == 0 {
        return 0;
    }
    if img_ptr.is_null() || mask_ptr.is_null() {
        return -3;
    }

    let wrap_hue = lh > uh;

    for oy in 0..out_h {
        let iy = (oy * step).min(img_h - 1);
        let src_row = img_ptr.offset(iy as isize * img_row_stride);
        let dst_row = mask_ptr.offset(oy as isize * mask_row_stride);

        for ox in 0..out_w {
            let ix = (ox * step).min(img_w - 1);
            let px = src_row.offset(ix as isize * img_col_stride);
            let (b, g, r) = if img_ch_stride == 1 {
                (*px, *px.add(1), *px.add(2))
            } else {
                (*px, *px.offset(img_ch_stride), *px.offset(img_ch_stride * 2))
            };

            let (h, s, v) = bgr_to_hsv_opencv(b, g, r);
            let sv_ok = s >= ls && s <= us && v >= lv && v <= uv;
            let h_ok = if wrap_hue {
                h >= lh || h <= uh
            } else {
                h >= lh && h <= uh
            };
            *dst_row.offset(ox as isize * mask_col_stride) = if sv_ok && h_ok { 255u8 } else { 0u8 };
        }
    }

    0
}
