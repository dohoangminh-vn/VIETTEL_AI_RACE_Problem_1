---------------------------------------------------------------------------
TypeError                                 Traceback (most recent call last)
/tmp/ipykernel_58/1234487670.py in <cell line: 0>()
     94                 cam = SimpleCamPrecise(row)
     95                 with torch.no_grad():
---> 96                     img = torch.clamp(render(cam, g, pp, bg)['render'], 0, 1)
     97                 arr = (img.cpu().numpy().transpose(1,2,0)*255).astype(np.uint8)
     98                 Image.fromarray(arr).save(os.path.join(out, row['image_name']), quality=95, subsampling=0)

TypeError: render() missing 1 required positional argument: 'kernel_size'