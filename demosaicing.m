%%%%%%%%%%%%%%%%%%%%%create mosaic data%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
filename ="photos/images.jpg";
im = imread(filename);
%cfaImage = rawread(filename);
I = demosaic(im, 'bggr');
imshow(im);
figure
imshow(I);

I = imread(filename);
figure,subplot(121),imshow(I)
th = 20;
[x,y,~]=size(I);
for ii=1:x
    for jj=1:y   
        I(ii,jj,1) = 0;I(ii,jj,2) = 255;I(ii,jj,3) = 0;
       
    end
end
subplot(122),imshow(I)