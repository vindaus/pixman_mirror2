/*
 * Copyright © 2025 Trung Lê
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */
#ifdef HAVE_CONFIG_H
#include <pixman-config.h>
#endif

#include "pixman-combine32.h"
#include "pixman-private.h"
#include "pixman-inlines.h"
#include <altivec.h>
#include <stdlib.h>
#include <string.h>

static force_inline vector unsigned char
vsx_splat_alpha (vector unsigned char pix)
{
    const vector unsigned char sel = (vector unsigned char){
#ifdef WORDS_BIGENDIAN
	0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x04, 0x04,
	0x08, 0x08, 0x08, 0x08, 0x0C, 0x0C, 0x0C, 0x0C,
#else
	0x03, 0x03, 0x03, 0x03, 0x07, 0x07, 0x07, 0x07,
	0x0B, 0x0B, 0x0B, 0x0B, 0x0F, 0x0F, 0x0F, 0x0F,
#endif
    };

    return vec_perm (pix, pix, sel);
}

static force_inline vector unsigned char
vsx_pix_multiply (vector unsigned char a, vector unsigned char b)
{
    const vector unsigned char sel = (vector unsigned char){
#ifdef WORDS_BIGENDIAN
	0x00, 0x10, 0x02, 0x12, 0x04, 0x14, 0x06, 0x16,
	0x08, 0x18, 0x0a, 0x1a, 0x0c, 0x1c, 0x0e, 0x1e,
#else
	0x01, 0x11, 0x03, 0x13, 0x05, 0x15, 0x07, 0x17,
	0x09, 0x19, 0x0b, 0x1b, 0x0d, 0x1d, 0x0f, 0x1f,
#endif
    };
    const vector unsigned short c128 = vec_splats ((unsigned short)128);
    vector unsigned short e = vec_mule (a, b);
    vector unsigned short o = vec_mulo (a, b);

    e = vec_adds (e, c128);
    o = vec_adds (o, c128);

    e = vec_adds (e, vec_sr (e, vec_splat_u16 (8)));
    o = vec_adds (o, vec_sr (o, vec_splat_u16 (8)));

    return (vector unsigned char)vec_perm (e, o, sel);
}

/* dest*~srca + src */
static force_inline vector unsigned char
vsx_over (vector unsigned char src,
	  vector unsigned char srca,
	  vector unsigned char dest)
{
    return vec_adds (src, vsx_pix_multiply (dest, vec_nor (srca, srca)));
}

static force_inline uint32_t
vsx_combine_over_u_pixel (uint32_t src, uint32_t dst)
{
    uint32_t a = ALPHA_8 (src);

    if (a == 0xff)
    {
	return src;
    }
    else if (src)
    {
	UN8x4_MUL_UN8_ADD_UN8x4 (dst, (~a & MASK), src);
    }

    return dst;
}

static void
vsx_combine_over_u_no_mask (uint32_t       *dest,
			    const uint32_t *src,
			    int             width)
{
    while (width >= 4)
    {
	vector unsigned char vs = vec_xl (0, (const unsigned char *)src);
	vector unsigned char vd = vec_xl (0, (unsigned char *)dest);

	vec_xst (vsx_over (vs, vsx_splat_alpha (vs), vd),
		 0, (unsigned char *)dest);

	src += 4;
	dest += 4;
	width -= 4;
    }

    while (width--)
    {
	*dest = vsx_combine_over_u_pixel (*src, *dest);
	src++;
	dest++;
    }
}

static void
vsx_combine_over_u_mask (uint32_t       *dest,
			 const uint32_t *src,
			 const uint32_t *mask,
			 int             width)
{
    while (width >= 4)
    {
	vector unsigned char vm = vec_xl (0, (const unsigned char *)mask);
	vector unsigned char vs = vec_xl (0, (const unsigned char *)src);
	vector unsigned char vd = vec_xl (0, (unsigned char *)dest);

	vs = vsx_pix_multiply (vs, vsx_splat_alpha (vm));

	vec_xst (vsx_over (vs, vsx_splat_alpha (vs), vd),
		 0, (unsigned char *)dest);

	mask += 4;
	src += 4;
	dest += 4;
	width -= 4;
    }

    while (width--)
    {
	uint32_t m = ALPHA_8 (*mask);
	uint32_t s = *src;

	UN8x4_MUL_UN8 (s, m);
	*dest = vsx_combine_over_u_pixel (s, *dest);

	mask++;
	src++;
	dest++;
    }
}

static void
vsx_combine_over_u (pixman_implementation_t *imp,
		    pixman_op_t              op,
		    uint32_t                *dest,
		    const uint32_t          *src,
		    const uint32_t          *mask,
		    int                      width)
{
    if (mask)
	vsx_combine_over_u_mask (dest, src, mask, width);
    else
	vsx_combine_over_u_no_mask (dest, src, width);
}

static void
vsx_combine_add_u_no_mask (uint32_t       *dest,
			   const uint32_t *src,
			   int             width)
{
    while (width >= 4)
    {
	vector unsigned char vs = vec_xl (0, (const unsigned char *)src);
	vector unsigned char vd = vec_xl (0, (unsigned char *)dest);

	vec_xst (vec_adds (vs, vd), 0, (unsigned char *)dest);

	src += 4;
	dest += 4;
	width -= 4;
    }

    while (width--)
    {
	uint32_t s = *src;
	uint32_t d = *dest;

	UN8x4_ADD_UN8x4 (d, s);
	*dest = d;

	src++;
	dest++;
    }
}

static void
vsx_combine_add_u_mask (uint32_t       *dest,
			const uint32_t *src,
			const uint32_t *mask,
			int             width)
{
    while (width >= 4)
    {
	vector unsigned char vm = vec_xl (0, (const unsigned char *)mask);
	vector unsigned char vs = vec_xl (0, (const unsigned char *)src);
	vector unsigned char vd = vec_xl (0, (unsigned char *)dest);

	vs = vsx_pix_multiply (vs, vsx_splat_alpha (vm));

	vec_xst (vec_adds (vs, vd), 0, (unsigned char *)dest);

	mask += 4;
	src += 4;
	dest += 4;
	width -= 4;
    }

    while (width--)
    {
	uint32_t m = ALPHA_8 (*mask);
	uint32_t s = *src;
	uint32_t d = *dest;

	UN8x4_MUL_UN8 (s, m);
	UN8x4_ADD_UN8x4 (d, s);
	*dest = d;

	mask++;
	src++;
	dest++;
    }
}

static void
vsx_combine_add_u (pixman_implementation_t *imp,
		   pixman_op_t              op,
		   uint32_t                *dest,
		   const uint32_t          *src,
		   const uint32_t          *mask,
		   int                      width)
{
    if (mask)
	vsx_combine_add_u_mask (dest, src, mask, width);
    else
	vsx_combine_add_u_no_mask (dest, src, width);
}

static void
vsx_composite_over_8888_8888 (pixman_implementation_t *imp,
			      pixman_composite_info_t *info)
{
    PIXMAN_COMPOSITE_ARGS (info);
    uint32_t *dst_line, *src_line;
    int       dst_stride, src_stride;

    PIXMAN_IMAGE_GET_LINE (
	dest_image, dest_x, dest_y, uint32_t, dst_stride, dst_line, 1);
    PIXMAN_IMAGE_GET_LINE (
	src_image, src_x, src_y, uint32_t, src_stride, src_line, 1);

    while (height--)
    {
	vsx_combine_over_u_no_mask (dst_line, src_line, width);

	dst_line += dst_stride;
	src_line += src_stride;
    }
}

static void
vsx_composite_src_x888_8888 (pixman_implementation_t *imp,
			     pixman_composite_info_t *info)
{
    PIXMAN_COMPOSITE_ARGS (info);
    uint32_t *dst_line, *src_line;
    int       dst_stride, src_stride;
    const vector unsigned char mask_ff000000 =
	(vector unsigned char) vec_splats ((unsigned int)0xff000000);

    PIXMAN_IMAGE_GET_LINE (
	dest_image, dest_x, dest_y, uint32_t, dst_stride, dst_line, 1);
    PIXMAN_IMAGE_GET_LINE (
	src_image, src_x, src_y, uint32_t, src_stride, src_line, 1);

    while (height--)
    {
	uint32_t *dst = dst_line;
	const uint32_t *src = src_line;
	int w = width;

	while (w >= 4)
	{
	    vector unsigned char vs =
		vec_xl (0, (const unsigned char *)src);

	    vec_xst (vec_or (vs, mask_ff000000), 0, (unsigned char *)dst);

	    src += 4;
	    dst += 4;
	    w -= 4;
	}

	while (w--)
	    *dst++ = *src++ | 0xff000000;

	dst_line += dst_stride;
	src_line += src_stride;
    }
}

typedef struct
{
    int       y;
    uint64_t *buffer;
} line_t;

typedef struct
{
    line_t         lines[2];
    pixman_fixed_t y;
    pixman_fixed_t x;
    uint64_t       data[1];
} bilinear_info_t;

/* The horizontal pass expands each a8r8g8b8 pixel pair into 8 unsigned
 * 16 bit channel values scaled by (1 << BILINEAR_INTERPOLATION_BITS),
 * stored in image memory channel order, one uint64_t per output pixel.
 */
static void
vsx_fetch_horizontal (bits_image_t *image, line_t *line,
		      int y, pixman_fixed_t x, pixman_fixed_t ux, int n)
{
    const uint32_t *bits = image->bits + y * image->rowstride;
    uint64_t *b = line->buffer;

    const vector unsigned char vzero = vec_splats ((unsigned char)0);
    const vector unsigned short vzero16 = vec_splats ((unsigned short)0);
    const vector unsigned short vmax =
	vec_splats ((unsigned short)(1 << BILINEAR_INTERPOLATION_BITS));
    const vector unsigned short vshift =
	vec_splats ((unsigned short)(16 - BILINEAR_INTERPOLATION_BITS));

    /* Select the left/right source pixel bytes of two pixel pairs,
     * zero extended to 16 bit channels.  The pairs are laid out in the
     * vector as l0 r0 l1 r1, four bytes each, in image memory order.
     */
#ifdef WORDS_BIGENDIAN
    const vector unsigned char sel_l = (vector unsigned char){
	0x10, 0x00, 0x10, 0x01, 0x10, 0x02, 0x10, 0x03,
	0x10, 0x08, 0x10, 0x09, 0x10, 0x0A, 0x10, 0x0B,
    };
    const vector unsigned char sel_r = (vector unsigned char){
	0x10, 0x04, 0x10, 0x05, 0x10, 0x06, 0x10, 0x07,
	0x10, 0x0C, 0x10, 0x0D, 0x10, 0x0E, 0x10, 0x0F,
    };
#else
    const vector unsigned char sel_l = (vector unsigned char){
	0x00, 0x10, 0x01, 0x10, 0x02, 0x10, 0x03, 0x10,
	0x08, 0x10, 0x09, 0x10, 0x0A, 0x10, 0x0B, 0x10,
    };
    const vector unsigned char sel_r = (vector unsigned char){
	0x04, 0x10, 0x05, 0x10, 0x06, 0x10, 0x07, 0x10,
	0x0C, 0x10, 0x0D, 0x10, 0x0E, 0x10, 0x0F, 0x10,
    };
#endif

    /* Lanes 0-3 track the position of the even output pixel, lanes 4-7
     * the odd one.  Only the fractional part survives the truncation
     * to 16 bits, which is all the weight computation needs.
     */
    vector unsigned short vx = (vector unsigned short) vec_mergeh (
	(vector unsigned long long) vec_splats ((unsigned short)x),
	(vector unsigned long long) vec_splats ((unsigned short)(x + ux)));
    const vector unsigned short vux =
	vec_splats ((unsigned short)(2 * ux));

    uint64_t p0, p1;

    while ((n -= 2) >= 0)
    {
	memcpy (&p1, bits + pixman_fixed_to_int (x + ux), sizeof p1);

    final_pixel:
	memcpy (&p0, bits + pixman_fixed_to_int (x), sizeof p0);
	x += 2 * ux;

	{
	    vector unsigned long long vp = vec_splats ((unsigned long long)p0);
	    vector unsigned char vpc;
	    vector unsigned short vl, vr, vw, viw, vout;

	    vp = vec_insert (p1, vp, 1);
	    vpc = (vector unsigned char) vp;

	    vl = (vector unsigned short) vec_perm (vpc, vzero, sel_l);
	    vr = (vector unsigned short) vec_perm (vpc, vzero, sel_r);

	    vw = vec_sr (vx, vshift);
	    viw = vec_sub (vmax, vw);
	    vx = vec_add (vx, vux);

	    vout = vec_mladd (vl, viw, vec_mladd (vr, vw, vzero16));

	    vec_xst (vout, 0, (unsigned short *)b);
	    b += 2;
	}
    }

    if (n == -1)
    {
	p1 = 0;
	goto final_pixel;
    }

    line->y = y;
}

static uint32_t *
vsx_fetch_bilinear_cover (pixman_iter_t *iter, const uint32_t *mask)
{
    pixman_fixed_t fx, ux;
    bilinear_info_t *info = iter->data;
    line_t *line0, *line1;
    int y0, y1;
    int32_t dist_y;
    int i;

    vector unsigned short vw;
    const vector unsigned int vzero32 = vec_splats ((unsigned int)0);
    const vector unsigned int vshift =
	vec_splats ((unsigned int)(2 * BILINEAR_INTERPOLATION_BITS));

    fx = info->x;
    ux = iter->image->common.transform->matrix[0][0];

    y0 = pixman_fixed_to_int (info->y);
    y1 = y0 + 1;

    line0 = &info->lines[y0 & 0x01];
    line1 = &info->lines[y1 & 0x01];

    if (line0->y != y0)
    {
	vsx_fetch_horizontal (
	    &iter->image->bits, line0, y0, fx, ux, iter->width);
    }

    if (line1->y != y1)
    {
	vsx_fetch_horizontal (
	    &iter->image->bits, line1, y1, fx, ux, iter->width);
    }

    dist_y = pixman_fixed_to_bilinear_weight (info->y);

    /* Interleave the top and bottom line weights so that vec_msum can
     * sum each top/bottom channel pair into a 32 bit lane in one go.
     */
    vw = vec_mergeh (
	vec_splats ((unsigned short)
		    ((1 << BILINEAR_INTERPOLATION_BITS) - dist_y)),
	vec_splats ((unsigned short)dist_y));

#define INTERPOLATE_2_PIXELS(t, b)                                             \
    vec_pack (                                                                 \
	vec_sr (vec_msum (vec_mergeh ((t), (b)), vw, vzero32), vshift),        \
	vec_sr (vec_msum (vec_mergel ((t), (b)), vw, vzero32), vshift))

    for (i = 0; i + 3 < iter->width; i += 4)
    {
	vector unsigned short vt0 =
	    vec_xl (0, (unsigned short *)(line0->buffer + i));
	vector unsigned short vb0 =
	    vec_xl (0, (unsigned short *)(line1->buffer + i));
	vector unsigned short vt1 =
	    vec_xl (0, (unsigned short *)(line0->buffer + i + 2));
	vector unsigned short vb1 =
	    vec_xl (0, (unsigned short *)(line1->buffer + i + 2));

	vector unsigned char vout = vec_packsu (
	    INTERPOLATE_2_PIXELS (vt0, vb0),
	    INTERPOLATE_2_PIXELS (vt1, vb1));

	vec_xst (vout, 0, (unsigned char *)(iter->buffer + i));
    }

    while (i < iter->width)
    {
	/* The line buffers have enough slack to read 16 bytes here
	 * even when only one pixel is left (see the allocation in
	 * vsx_bilinear_cover_iter_init).
	 */
	vector unsigned short vt0 =
	    vec_xl (0, (unsigned short *)(line0->buffer + i));
	vector unsigned short vb0 =
	    vec_xl (0, (unsigned short *)(line1->buffer + i));

	vector unsigned short vpx = INTERPOLATE_2_PIXELS (vt0, vb0);
	vector unsigned char vout = vec_packsu (vpx, vpx);

	if (iter->width - i == 1)
	{
	    iter->buffer[i] = vec_extract ((vector unsigned int) vout, 0);
	    i++;
	}
	else
	{
	    uint64_t p = vec_extract ((vector unsigned long long) vout, 0);

	    memcpy (iter->buffer + i, &p, sizeof p);
	    i += 2;
	}
    }

#undef INTERPOLATE_2_PIXELS

    info->y += iter->image->common.transform->matrix[1][1];

    return iter->buffer;
}

static void
vsx_bilinear_cover_iter_fini (pixman_iter_t *iter)
{
    free (iter->data);
}

static void
vsx_bilinear_cover_iter_init (pixman_iter_t            *iter,
			      const pixman_iter_info_t *iter_info)
{
    int width = iter->width;
    bilinear_info_t *info;
    pixman_vector_t v;

    /* Reference point is the center of the pixel */
    v.vector[0] = pixman_int_to_fixed (iter->x) + pixman_fixed_1 / 2;
    v.vector[1] = pixman_int_to_fixed (iter->y) + pixman_fixed_1 / 2;
    v.vector[2] = pixman_fixed_1;

    if (!pixman_transform_point_3d (iter->image->common.transform, &v))
	goto fail;

    info = malloc (sizeof (*info) + (2 * width - 1) * sizeof (uint64_t) + 64);
    if (!info)
	goto fail;

    info->x = v.vector[0] - pixman_fixed_1 / 2;
    info->y = v.vector[1] - pixman_fixed_1 / 2;

#define ALIGN(addr)							\
    ((void *)((((uintptr_t)(addr)) + 15) & (~15)))

    /* It is safe to set the y coordinates to -1 initially
     * because COVER_CLIP_BILINEAR ensures that we will only
     * be asked to fetch lines in the [0, height) interval
     */
    info->lines[0].y = -1;
    info->lines[0].buffer = ALIGN (&(info->data[0]));
    info->lines[1].y = -1;
    info->lines[1].buffer = ALIGN (info->lines[0].buffer + width);

    iter->get_scanline = vsx_fetch_bilinear_cover;
    iter->fini = vsx_bilinear_cover_iter_fini;

    iter->data = info;
    return;

fail:
    /* Something went wrong, either a bad matrix or OOM; in such cases,
     * we don't guarantee any particular rendering.
     */
    _pixman_log_error (
	FUNC, "Allocation failure or bad matrix, skipping rendering\n");

    iter->get_scanline = _pixman_iter_get_scanline_noop;
    iter->fini = NULL;
}

static const pixman_iter_info_t vsx_iters[] =
{
    { PIXMAN_a8r8g8b8,
      (FAST_PATH_STANDARD_FLAGS		|
       FAST_PATH_SCALE_TRANSFORM	|
       FAST_PATH_BILINEAR_FILTER	|
       FAST_PATH_SAMPLES_COVER_CLIP_BILINEAR),
      ITER_NARROW | ITER_SRC,
      vsx_bilinear_cover_iter_init,
      NULL, NULL
    },

    { PIXMAN_null },
};

static const pixman_fast_path_t vsx_fast_paths[] =
{
    PIXMAN_STD_FAST_PATH (OVER, a8r8g8b8, null, a8r8g8b8, vsx_composite_over_8888_8888),
    PIXMAN_STD_FAST_PATH (OVER, a8r8g8b8, null, x8r8g8b8, vsx_composite_over_8888_8888),
    PIXMAN_STD_FAST_PATH (OVER, a8b8g8r8, null, a8b8g8r8, vsx_composite_over_8888_8888),
    PIXMAN_STD_FAST_PATH (OVER, a8b8g8r8, null, x8b8g8r8, vsx_composite_over_8888_8888),

    PIXMAN_STD_FAST_PATH (SRC, x8r8g8b8, null, a8r8g8b8, vsx_composite_src_x888_8888),
    PIXMAN_STD_FAST_PATH (SRC, x8b8g8r8, null, a8b8g8r8, vsx_composite_src_x888_8888),

    { PIXMAN_OP_NONE },
};

pixman_implementation_t *
_pixman_implementation_create_vsx (pixman_implementation_t *fallback)
{
    pixman_implementation_t *imp =
	_pixman_implementation_create (fallback, vsx_fast_paths);

    imp->combine_32[PIXMAN_OP_OVER] = vsx_combine_over_u;
    imp->combine_32[PIXMAN_OP_ADD]  = vsx_combine_add_u;

    imp->iter_info = vsx_iters;

    return imp;
}
